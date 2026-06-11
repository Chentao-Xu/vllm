# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.nn import Module

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.platforms import current_platform
from vllm.utils import flashinfer as vllm_flashinfer


if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

ACTIVATION_SCHEMES = ["static", "dynamic"]
ACTIVATION_COMPUTE_DTYPES = ["mxfp8", "mxfp4"]
ROTATION_SCHEMES = [
    "none",
    "hadamard_block32_plain",
    "hadamard_block32",
    "hadamard_block32_random_sign",
    "hadamard_block32_random_perm",
]
DEFAULT_ROTATION_IGNORED_LAYERS = [
    "qkv_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "lm_head",
]

logger = init_logger(__name__)


@dataclass(frozen=True)
class Mxfp4RotationState:
    signs: Optional[torch.Tensor] = None
    permutation: Optional[torch.Tensor] = None


def _stable_seed_from_name(name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def build_mxfp4_rotation_state(
    width: int,
    block_size: int,
    device: torch.device | str,
    layer_name: str,
    *,
    use_signs: bool = True,
    use_permutation: bool = False,
) -> Mxfp4RotationState:
    if width % block_size != 0:
        raise RuntimeError(
            f"MXFP4 rotation state requires width={width} to be divisible by "
            f"block_size={block_size}"
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed_from_name(layer_name))

    signs = None
    permutation = None
    if use_signs:
        sign_bits = torch.randint(
            0,
            2,
            (width,),
            generator=generator,
            dtype=torch.int8,
            device="cpu",
        )
        signs = sign_bits.mul_(2).sub_(1).to(device=device, dtype=torch.float32)
    if use_permutation:
        blocks = []
        for block_start in range(0, width, block_size):
            block_perm = torch.randperm(block_size, generator=generator)
            blocks.append(block_perm.add_(block_start))
        permutation = torch.cat(blocks).to(device=device, dtype=torch.long)

    return Mxfp4RotationState(signs=signs, permutation=permutation)


def parse_mxfp4_scale_candidates(raw: str) -> list[float]:
    candidates: list[float] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = float(item)
        except ValueError:
            continue
        if value > 0:
            candidates.append(value)
    return candidates


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %.4f", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Ignoring non-positive %s=%r; using %.4f", name, raw, default)
        return default
    return value


def mxfp4_quantize_with_scale_multiplier(
    a: torch.Tensor,
    multiplier: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer import mxfp4_quantize

    if multiplier == 1.0:
        return mxfp4_quantize(a)
    return mxfp4_quantize(a * float(multiplier))


def mxfp4_fake_quant_with_scale_multiplier(
    a: torch.Tensor,
    multiplier: float,
) -> torch.Tensor:
    from flashinfer import mxfp4_dequantize

    q, scale = mxfp4_quantize_with_scale_multiplier(a, multiplier)
    dequant = mxfp4_dequantize(q, scale).to(device=a.device, dtype=a.dtype)
    if multiplier != 1.0:
        dequant = dequant / float(multiplier)
    return dequant.contiguous()


def choose_mxfp4_weight_scale_multiplier(
    weight: torch.Tensor,
    candidates: list[float],
) -> float:
    if not candidates:
        return 1.0
    if len(candidates) == 1:
        return candidates[0]

    from flashinfer import mxfp4_dequantize

    best_multiplier = candidates[0]
    best_mse = float("inf")
    with torch.no_grad():
        for multiplier in candidates:
            qweight, qscale = mxfp4_quantize_with_scale_multiplier(
                weight,
                multiplier,
            )
            dequant = mxfp4_dequantize(qweight, qscale).to(
                device=weight.device,
                dtype=torch.float32,
            )
            dequant = dequant / float(multiplier)
            mse = (weight.float() - dequant).pow(2).mean().item()
            if mse < best_mse:
                best_mse = mse
                best_multiplier = multiplier
    return best_multiplier


def pad_mxfp4_weight_for_flashinfer(
    weight: torch.Tensor,
    alignment: int = 128,
    row_alignment: int = 128,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Pad dense BF16/FP16 weight for FlashInfer MXFP4 path."""
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight for MXFP4 FlashInfer path, got shape {tuple(weight.shape)}"
        )

    orig_n, orig_k = weight.shape
    pad_n = (-orig_n) % row_alignment
    pad_k = (-orig_k) % alignment
    if pad_n > 0 or pad_k > 0:
        weight = torch.nn.functional.pad(weight, (0, pad_k, 0, pad_n)).contiguous()
    return weight, orig_n, orig_k, pad_n, pad_k


def pad_mxfp4_input_for_flashinfer(
    x2d: torch.Tensor,
    expected_k: int,
    row_alignment: int = 128,
) -> tuple[torch.Tensor, int, int]:
    """Pad input rows and K-dimension to FlashInfer MXFP4 expected sizes."""
    orig_m = x2d.shape[0]
    input_k = x2d.shape[-1]
    pad_m = (-orig_m) % row_alignment
    if input_k == expected_k:
        padded = x2d
    elif input_k < expected_k:
        padded = torch.nn.functional.pad(x2d, (0, expected_k - input_k))
    else:
        raise RuntimeError(
            f"Input hidden size {input_k} exceeds expected {expected_k} for MXFP4 matmul"
        )

    if pad_m > 0:
        padded = torch.nn.functional.pad(padded, (0, 0, 0, pad_m))

    return padded.contiguous(), orig_m, pad_m


def slice_mxfp4_flashinfer_rows(
    out2d: torch.Tensor,
    orig_m: int,
) -> torch.Tensor:
    """Slice FlashInfer MXFP4 output rows back to original token count."""
    if out2d.shape[0] < orig_m:
        raise RuntimeError(
            f"Output row count {out2d.shape[0]} is smaller than original {orig_m}"
        )
    if out2d.shape[0] == orig_m:
        return out2d
    return out2d[:orig_m].contiguous()


def slice_mxfp4_flashinfer_output(
    out2d: torch.Tensor,
    orig_n: int,
) -> torch.Tensor:
    """Slice FlashInfer MXFP4 output back to original output size."""
    if out2d.shape[-1] < orig_n:
        raise RuntimeError(
            f"Output hidden size {out2d.shape[-1]} is smaller than original {orig_n}"
        )
    if out2d.shape[-1] == orig_n:
        return out2d
    return out2d[:, :orig_n].contiguous()


def apply_mxfp4_hadamard_block_rotation(
    x: torch.Tensor,
    block_size: int,
    rotation_state: Optional[Mxfp4RotationState] = None,
) -> torch.Tensor:
    """Apply an orthonormal Hadamard rotation inside each MXFP4 block."""
    if x.ndim != 2:
        raise ValueError(
            f"Expected a 2D tensor for MXFP4 block rotation, got shape {tuple(x.shape)}"
        )
    if block_size <= 0 or block_size & (block_size - 1) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise RuntimeError(
            f"MXFP4 rotation requires K={x.shape[-1]} to be divisible by "
            f"block_size={block_size}"
        )

    if rotation_state is not None and rotation_state.signs is not None:
        x = x * rotation_state.signs.to(device=x.device, dtype=x.dtype)

    y = x.reshape(x.shape[0], x.shape[1] // block_size, block_size)
    base_shape = y.shape[:-1]
    h = 1
    while h < block_size:
        y = y.reshape(*y.shape[:-1], block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.cat((a + b, a - b), dim=-1).reshape(*base_shape,
                                                       block_size)
        h *= 2

    scale = block_size ** -0.5
    out = y.reshape_as(x).mul_(scale)
    if rotation_state is not None and rotation_state.permutation is not None:
        out = out.index_select(
            dim=-1,
            index=rotation_state.permutation.to(device=x.device),
        )
    return out.contiguous()


class Mxfp4FlashinferConfig(QuantizationConfig):
    """Config class for custom MXFP4 linear quantization."""

    def __init__(
        self,
        activation_scheme: str = "dynamic",
        ignored_layers: Optional[list[str]] = None,
        skip_with_substr: bool = False,
        rotation_scheme: str = "none",
        rotation_ignored_layers: Optional[list[str]] = None,
    ) -> None:
        super().__init__()

        if activation_scheme not in ACTIVATION_SCHEMES:
            raise ValueError(
                f"Unsupported activation scheme {activation_scheme}")
        if rotation_scheme not in ROTATION_SCHEMES:
            raise ValueError(f"Unsupported rotation scheme {rotation_scheme}")
        self.activation_scheme = activation_scheme
        self.ignored_layers = ignored_layers or []
        self.skip_with_substr = skip_with_substr
        self.rotation_scheme = rotation_scheme
        self.rotation_ignored_layers = (
            rotation_ignored_layers
            if rotation_ignored_layers is not None
            else DEFAULT_ROTATION_IGNORED_LAYERS
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "my_mxfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        if self.ignored_layers is not None:
            self.ignored_layers = hf_to_vllm_mapper.apply_list(
                self.ignored_layers)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mxfp4FlashinferConfig":
        activation_scheme = cls.get_from_keys_or(config, ["activation_scheme"],
                                                 "dynamic")
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None)
        if not ignored_layers:
            ignored_layers = cls.get_from_keys_or(config,
                                                  ["modules_to_not_convert"],
                                                  None)
        skip_with_substr = cls.get_from_keys_or(config, ["skip_with_substr"],
                                                False)
        rotation_scheme = os.environ.get(
            "VLLM_MY_MXFP4_ROTATION_SCHEME",
            cls.get_from_keys_or(config, ["rotation_scheme"], "none"),
        )
        rotation_ignored_layers = cls.get_from_keys_or(
            config, ["rotation_ignored_layers"], None)
        env_rotation_ignored_layers = os.environ.get(
            "VLLM_MY_MXFP4_ROTATION_IGNORED_LAYERS")
        if env_rotation_ignored_layers is not None:
            rotation_ignored_layers = [
                layer.strip()
                for layer in env_rotation_ignored_layers.split(",")
                if layer.strip()
            ]
        return cls(activation_scheme=activation_scheme,
                   ignored_layers=ignored_layers,
                   skip_with_substr=skip_with_substr,
                   rotation_scheme=rotation_scheme,
                   rotation_ignored_layers=rotation_ignored_layers)


    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> Optional["QuantizeMethodBase"]:
        if current_platform.is_xpu():
            return self.get_xpu_quant_method(layer, prefix)
        if isinstance(layer, LinearBase):
            is_skipped = is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                skip_with_substr=self.skip_with_substr,
            )
            is_vision_layer = prefix.startswith("visual.") or ".visual." in prefix
            if is_skipped and is_vision_layer:
                logger.warning(
                    "\033[92m[QuantScope] Skip quantization for vision layer: %s\033[0m",
                    prefix,
                )
            if (self.skip_with_substr and is_vision_layer
                    and any("visual" in name for name in self.ignored_layers)):
                assert is_skipped, (
                    f"TEMP ASSERTION FAILED: visual layer should be skipped in "
                    f"llm_only verification mode, but got quantized: {prefix}"
                )
            if is_skipped:
                return UnquantizedLinearMethod()
            rotation_scheme = self.rotation_scheme
            if any(layer_name in prefix
                   for layer_name in self.rotation_ignored_layers):
                rotation_scheme = "none"
            return Mxfp4FlashinferLinearMethod(self, rotation_scheme)
        return None

    def get_cache_scale(self, name: str) -> Optional[str]:
        if name.endswith(".output_scale") and ".k_proj" in name:
            return name.replace(".k_proj.output_scale", ".attn.k_scale")
        if name.endswith(".output_scale") and ".v_proj" in name:
            return name.replace(".v_proj.output_scale", ".attn.v_scale")
        if name.endswith(".output_scale") and ".q_proj" in name:
            return name.replace(".q_proj.output_scale", ".attn.q_scale")
        if name.endswith("self_attn.prob_output_scale"):
            return name.replace(".prob_output_scale", ".attn.prob_scale")
        return None


class Mxfp4FlashinferLinearMethod(LinearMethodBase):

    def __init__(self, quant_config: Mxfp4FlashinferConfig,
                 rotation_scheme: Optional[str] = None):
        self.quant_config = quant_config
        self.out_dtype = torch.get_default_dtype()
        self.group_size = 32
        self.rotation_scheme = rotation_scheme or quant_config.rotation_scheme
        self.use_rotation_signs = self.rotation_scheme in (
            "hadamard_block32",
            "hadamard_block32_random_sign",
            "hadamard_block32_random_perm",
        )
        self.use_rotation_permutation = (
            self.rotation_scheme == "hadamard_block32_random_perm"
        )
        self.weight_scale_multiplier = _env_float(
            "VLLM_MY_MXFP4_WEIGHT_SCALE_MULTIPLIER",
            1.0,
        )
        self.act_scale_multiplier = _env_float(
            "VLLM_MY_MXFP4_ACT_SCALE_MULTIPLIER",
            1.0,
        )
        self.activation_compute_dtype = os.environ.get(
            "VLLM_MY_MXFP4_ACT_COMPUTE_DTYPE",
            "mxfp8",
        ).lower()
        if self.activation_compute_dtype not in ACTIVATION_COMPUTE_DTYPES:
            raise ValueError(
                "Unsupported VLLM_MY_MXFP4_ACT_COMPUTE_DTYPE="
                f"{self.activation_compute_dtype!r}; expected one of "
                f"{ACTIVATION_COMPUTE_DTYPES}"
            )
        self.weight_scale_candidates = parse_mxfp4_scale_candidates(
            os.environ.get("VLLM_MY_MXFP4_WEIGHT_SCALE_CANDIDATES", "")
        )

    def _get_rotation_state(
        self,
        layer: torch.nn.Module,
        width: int,
        device: torch.device | str,
    ) -> Optional[Mxfp4RotationState]:
        if self.rotation_scheme == "none":
            return None
        if self.rotation_scheme == "hadamard_block32_plain":
            return Mxfp4RotationState()
        state = getattr(layer, "mxfp4_rotation_state", None)
        if state is not None:
            return state
        layer_name = getattr(layer, "prefix", layer.__class__.__name__)
        return build_mxfp4_rotation_state(
            width,
            self.group_size,
            device,
            f"{layer_name}:{width}:{self.rotation_scheme}",
            use_signs=self.use_rotation_signs,
            use_permutation=self.use_rotation_permutation,
        )

    def _maybe_rotate_k_blocks(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.rotation_scheme == "none":
            return x
        if self.rotation_scheme.startswith("hadamard_block32"):
            state = self._get_rotation_state(layer, x.shape[-1], x.device)
            return apply_mxfp4_hadamard_block_rotation(
                x,
                self.group_size,
                state,
            )
        raise RuntimeError(f"Unsupported MXFP4 rotation scheme: {self.rotation_scheme}")

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        weight = ModelWeightParameter(data=torch.empty(
            output_size_per_partition,
            input_size_per_partition,
            dtype=params_dtype),
                                        input_dim=1,
                                        output_dim=0,
                                        weight_loader=weight_loader)
        layer.register_parameter("weight", weight)
        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                max(1, input_size_per_partition // self.group_size),
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: Module) -> None:
        # Prefer FlashInfer-native MXFP4 quantization for weights when available,
        # because the GEMM path consumes packed uint8 weights and uint8 scales.
        padded_weight, orig_n, orig_k, pad_n, pad_k = (
            pad_mxfp4_weight_for_flashinfer(
                layer.weight.data,
                alignment=128,
                row_alignment=128,
            )
        )

        layer.orig_N = orig_n
        layer.orig_K = orig_k
        layer.pad_N = pad_n
        layer.pad_K = pad_k
        layer.mxfp4_expected_n = orig_n + pad_n
        layer.mxfp4_expected_k = orig_k + pad_k
        # if pad_n > 0 or pad_k > 0:
        #     logger.warning(
        #         "[TempPadding][MXFP4][weight] layer=%s orig_shape=(%d, %d) "
        #         "padded_shape=(%d, %d) pad_n=%d pad_k=%d",
        #         getattr(layer, "prefix", layer.__class__.__name__),
        #         orig_n,
        #         orig_k,
        #         layer.mxfp4_expected_n,
        #         layer.mxfp4_expected_k,
        #         pad_n,
        #         pad_k,
        #     )

        if self.rotation_scheme != "none":
            layer.mxfp4_rotation_scheme = self.rotation_scheme
            layer.mxfp4_rotation_state = self._get_rotation_state(
                layer,
                padded_weight.shape[-1],
                padded_weight.device,
            )
            padded_weight = self._maybe_rotate_k_blocks(layer, padded_weight)

        weight_scale_multiplier = self.weight_scale_multiplier
        if self.weight_scale_candidates:
            weight_scale_multiplier = choose_mxfp4_weight_scale_multiplier(
                padded_weight,
                self.weight_scale_candidates,
            )
            logger.warning(
                "[my_mxfp4] selected weight scale multiplier %.4f from %s for %s",
                weight_scale_multiplier,
                self.weight_scale_candidates,
                getattr(layer, "prefix", layer.__class__.__name__),
            )
        layer.mxfp4_weight_scale_multiplier = weight_scale_multiplier
        weight_q, weight_s = mxfp4_quantize_with_scale_multiplier(
            padded_weight,
            weight_scale_multiplier,
        )
        if self.activation_compute_dtype == "mxfp8":
            weight_fake = mxfp4_fake_quant_with_scale_multiplier(
                padded_weight,
                weight_scale_multiplier,
            )
            weight_mxfp8, weight_mxfp8_scale = mxfp8_e4m3_quantize(
                weight_fake.contiguous(),
                is_sf_swizzled_layout=True,
            )
            layer.weight = torch.nn.Parameter(weight_mxfp8.contiguous(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(weight_mxfp8_scale.contiguous(), requires_grad=False)
        else:
            layer.weight = torch.nn.Parameter(weight_q.contiguous(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(weight_s.contiguous(), requires_grad=False)
        return


    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from flashinfer import mm_fp4
        from flashinfer.autotuner import AutoTuner

        weight = getattr(layer, "weight", None)
        weight_scale = getattr(layer, "weight_scale", None)
        if weight is None or weight_scale is None:
            raise RuntimeError("FlashInfer MXFP4 weights are not initialized")

        input_orig_shape = x.shape
        input_2d = x.reshape(-1, input_orig_shape[-1]).contiguous()

        expected_k = getattr(layer, "mxfp4_expected_k", None)
        if expected_k is None:
            expected_k = int(weight.shape[1]) * 2
        expected_k = int(expected_k)
        if expected_k % self.group_size != 0:
            raise RuntimeError(
                f"MXFP4 expected_k={expected_k} for layer "
                f"{getattr(layer, 'prefix', layer.__class__.__name__)} is not divisible by "
                f"{self.group_size}"
            )

        input_2d, orig_m, _pad_m = pad_mxfp4_input_for_flashinfer(
            input_2d,
            expected_k,
            row_alignment=128,
        )
        # if _pad_m > 0 or input_orig_shape[-1] != expected_k:
        #     logger.warning(
        #         "[TempPadding][MXFP4][input] layer=%s orig_shape=(%d, %d) "
        #         "padded_shape=(%d, %d) pad_m=%d pad_k=%d",
        #         getattr(layer, "prefix", layer.__class__.__name__),
        #         orig_m,
        #         input_orig_shape[-1],
        #         input_2d.shape[0],
        #         input_2d.shape[-1],
        #         _pad_m,
        #         expected_k - input_orig_shape[-1],
        #     )
        if input_2d.shape[-1] != expected_k:
            raise RuntimeError(
                f"MXFP4 input padding failed for layer "
                f"{getattr(layer, 'prefix', layer.__class__.__name__)}: got "
                f"{input_2d.shape[-1]}, expected {expected_k}"
            )

        input_2d = self._maybe_rotate_k_blocks(layer, input_2d)
        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        output_multiplier = (
            float(self.act_scale_multiplier)
            * float(getattr(layer, "mxfp4_weight_scale_multiplier", 1.0))
        )

        if self.activation_compute_dtype == "mxfp8":
            input_for_quant = input_2d
            if self.act_scale_multiplier != 1.0:
                input_for_quant = input_for_quant * float(self.act_scale_multiplier)
            x_quant, x_scale = mxfp8_e4m3_quantize(
                input_for_quant,
                is_sf_swizzled_layout=True,
            )
            output = vllm_flashinfer.mm_mxfp8(
                x_quant,
                weight.t().contiguous(),
                x_scale,
                weight_scale,
                out_dtype=out_dtype,
                backend="cutlass",
            )
            if self.act_scale_multiplier != 1.0:
                output = output / output.new_tensor(float(self.act_scale_multiplier))
        else:
            x_quant, x_scale = mxfp4_quantize_with_scale_multiplier(
                input_2d,
                self.act_scale_multiplier,
            )

            def run_mm_fp4() -> torch.Tensor:
                alpha = None
                if output_multiplier != 1.0:
                    alpha = torch.tensor(
                        [1.0 / output_multiplier],
                        device=x_quant.device,
                        dtype=torch.float32,
                    )
                return mm_fp4(
                    x_quant,
                    weight.t(),
                    x_scale,
                    weight_scale.t(),
                    alpha=alpha,
                    out_dtype=out_dtype,
                    block_size=self.group_size,
                    backend="cudnn",
                    use_nvfp4=False,
                )

            try:
                output = run_mm_fp4()
            except RuntimeError as err:
                if "Plan index" not in str(err):
                    raise
                logger.warning(
                    "FlashInfer cuDNN FP4 tactic cache mismatch for MXFP4; "
                    "clearing autotuner cache and retrying once."
                )
                AutoTuner.get().clear_cache()
                output = run_mm_fp4()

        output = slice_mxfp4_flashinfer_rows(output, int(orig_m))
        orig_n = getattr(layer, "orig_N", weight.shape[0])
        output = slice_mxfp4_flashinfer_output(output, int(orig_n))

        if bias is not None:
            if bias.shape[0] != output.shape[-1]:
                raise RuntimeError(
                    f"Bias shape {tuple(bias.shape)} does not match MXFP4 output "
                    f"shape {tuple(output.shape)} after slicing"
                )
            output = output + bias
        return output.reshape(*input_orig_shape[:-1], output.shape[-1])
