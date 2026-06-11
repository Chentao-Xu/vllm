# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.nn import Module
from torchao.prototype.mx_formats.rotation import (
    RotationManifest,
    apply_block_rotation,
    load_rotation_manifest,
)

from vllm import _custom_ops as ops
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
from vllm.model_executor.layers.quantization.qutlass_utils import to_blocked
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

_QUTLASS_ABS_MAX_MXFP4_GLOBAL_SCALE = 3.0


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _quantize_mxfp8_e4m3_for_cutlass(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return ops.mxfp8_quantize_cutlass_layout(x)


def _quantize_mxfp4_e2m1_for_cutlass(
    weight: torch.Tensor,
    multiplier: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The dense CUTLASS MXFP8xMXFP4 GEMM expects the same MXFP4 packing/layout
    # produced by qutlass fusedQuantizeMx, not FlashInfer's mxfp4_quantize.
    h = torch.eye(32, device=weight.device, dtype=weight.dtype)
    quant_input = weight if multiplier == 1.0 else weight * float(multiplier)
    return ops.fusedQuantizeMx(quant_input, h, method="abs_max")


def _dequantize_mxfp4(
    x_e2m1: torch.Tensor,
    x_e8m0: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_i64 = x_e2m1.view(torch.uint8).to(torch.int64)
    x_unpacked = torch.stack([x_i64 & 0xF, (x_i64 >> 4) & 0xF],
                             dim=-1).flatten(start_dim=-2)
    grid = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=x_e2m1.device,
    )
    x_fp4 = grid[x_unpacked]
    scales = x_e8m0.to(torch.float32)
    x = (x_fp4.unflatten(dim=-1, sizes=(-1, 32)) *
         scales[..., None]).flatten(start_dim=-2)
    return x.to(dtype)


class Mxfp8Mxfp4Config(QuantizationConfig):
    """Dense W4A8 config: activation MXFP8, weight MXFP4, output bf16/fp16."""

    def __init__(
        self,
        ignored_layers: Optional[list[str]] = None,
        skip_with_substr: bool = False,
    ) -> None:
        super().__init__()
        env_ignored_layers = os.getenv("VLLM_MXFP8_MXFP4_IGNORED_LAYERS")
        if env_ignored_layers:
            ignored_layers = [
                layer.strip() for layer in env_ignored_layers.split(",")
                if layer.strip()
            ]
        env_skip_with_substr = os.getenv("VLLM_MXFP8_MXFP4_SKIP_WITH_SUBSTR")
        if env_skip_with_substr is not None:
            skip_with_substr = env_skip_with_substr.lower() in (
                "1", "true", "yes", "on")
        env_only_layers = os.getenv("VLLM_MXFP8_MXFP4_ONLY_LAYERS")
        self.only_layers = []
        if env_only_layers:
            self.only_layers = [
                layer.strip() for layer in env_only_layers.split(",")
                if layer.strip()
            ]
        self.ignored_layers = ignored_layers or []
        self.skip_with_substr = skip_with_substr
        self.weight_scale_multiplier = _env_float(
            "VLLM_MXFP8_MXFP4_WEIGHT_SCALE_MULTIPLIER", 1.0)
        self.weight_global_scale = _env_float(
            "VLLM_MXFP8_MXFP4_WEIGHT_GLOBAL_SCALE",
            _QUTLASS_ABS_MAX_MXFP4_GLOBAL_SCALE)
        self.debug_dequant_weight_mm = os.getenv(
            "VLLM_MXFP8_MXFP4_DEBUG_DEQUANT_WEIGHT_MM",
            "").lower() in ("1", "true", "yes", "on")
        self.rotation_manifest_path = os.getenv(
            "VLLM_MXFP8_MXFP4_ROTATION_MANIFEST")
        self.rotation_manifest: Optional[RotationManifest] = None
        if self.rotation_manifest_path:
            self.rotation_manifest = load_rotation_manifest(
                self.rotation_manifest_path)

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mxfp8_mxfp4"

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
    def from_config(cls, config: dict[str, Any]) -> "Mxfp8Mxfp4Config":
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None)
        skip_with_substr = cls.get_from_keys_or(config, ["skip_with_substr"],
                                                False)
        if not ignored_layers:
            ignored_layers = cls.get_from_keys_or(config,
                                                  ["modules_to_not_convert"],
                                                  None)
        return cls(ignored_layers=ignored_layers,
                   skip_with_substr=skip_with_substr)

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> Optional[QuantizeMethodBase]:
        if isinstance(layer, LinearBase):
            if self.only_layers and not any(name in prefix
                                            for name in self.only_layers):
                return UnquantizedLinearMethod()
            if is_layer_skipped(prefix=prefix,
                                ignored_layers=self.ignored_layers,
                                fused_mapping=self.packed_modules_mapping,
                                skip_with_substr=self.skip_with_substr):
                return UnquantizedLinearMethod()
            return Mxfp8Mxfp4LinearMethod(self, prefix)
        return None


class Mxfp8Mxfp4LinearMethod(LinearMethodBase):

    def __init__(
        self,
        quant_config: Mxfp8Mxfp4Config,
        prefix: Optional[str] = None,
    ):
        self.quant_config = quant_config
        self.prefix = prefix

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        manifest = self.quant_config.rotation_manifest
        if manifest is None:
            return x
        if self.prefix is None:
            raise ValueError(
                "MXFP8xMXFP4 rotation requires the vLLM layer prefix")
        spec = manifest.layer(
            self.prefix,
            x.shape[-1],
            allow_partitioned_width=True,
        )
        return apply_block_rotation(x, spec)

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
        del input_size, output_size
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("MXFP8xMXFP4 currently expects bf16/fp16 weights.")

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        weight = ModelWeightParameter(
            data=torch.empty(output_size_per_partition,
                             input_size_per_partition,
                             dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: Module) -> None:
        if not (current_platform.has_device_capability(100)
                or current_platform.has_device_capability(120)):
            raise RuntimeError("MXFP8xMXFP4 requires Blackwell SM100/SM120.")

        weight = self._apply_rotation(layer.weight.data.contiguous())
        orig_n, orig_k = weight.shape
        pad_n = (-orig_n) % 128
        pad_k = (-orig_k) % 128
        if pad_n or pad_k:
            weight = torch.nn.functional.pad(weight, (0, pad_k, 0, pad_n))

        qweight, weight_scale = _quantize_mxfp4_e2m1_for_cutlass(
            weight, self.quant_config.weight_scale_multiplier)
        weight_scale_unblocked = weight_scale[:weight.shape[0],
                                              :weight.shape[1] // 32]
        weight_scale = to_blocked(weight_scale, backend="triton").view(
            torch.uint8)

        layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(weight_scale,
                                                requires_grad=False)
        if self.quant_config.debug_dequant_weight_mm:
            layer.weight_scale_unblocked = torch.nn.Parameter(
                weight_scale_unblocked, requires_grad=False)
        layer.orig_output_size = orig_n
        layer.orig_input_size = orig_k
        layer.padded_output_size = weight.shape[0]
        layer.padded_input_size = weight.shape[1]

    def apply(self,
              layer: torch.nn.Module,
              x: torch.Tensor,
              bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        x_2d = self._apply_rotation(x_2d)
        if x_2d.shape[-1] > layer.padded_input_size:
            raise RuntimeError(
                f"Input K={x_2d.shape[-1]} exceeds padded K="
                f"{layer.padded_input_size} for MXFP8xMXFP4 linear.")
        if x_2d.shape[-1] < layer.padded_input_size:
            x_2d = torch.nn.functional.pad(
                x_2d, (0, layer.padded_input_size - x_2d.shape[-1]))

        if self.quant_config.debug_dequant_weight_mm:
            weight = _dequantize_mxfp4(layer.weight,
                                       layer.weight_scale_unblocked, x.dtype)
            if self.quant_config.weight_global_scale != 1.0:
                weight = weight / float(self.quant_config.weight_global_scale)
            if self.quant_config.weight_scale_multiplier != 1.0:
                weight = weight / float(
                    self.quant_config.weight_scale_multiplier)
            out = torch.mm(x_2d, weight.t())
            out = out[:, :layer.orig_output_size]
            if bias is not None:
                out = out + bias
            return out.view(*orig_shape[:-1], layer.orig_output_size)

        x_q, x_scale = _quantize_mxfp8_e4m3_for_cutlass(x_2d)
        out = ops.cutlass_mxfp8_mxfp4_mm(x_q, layer.weight, x_scale,
                                         layer.weight_scale, x.dtype)
        if self.quant_config.weight_global_scale != 1.0:
            out = out / float(self.quant_config.weight_global_scale)
        if self.quant_config.weight_scale_multiplier != 1.0:
            out = out / float(self.quant_config.weight_scale_multiplier)
        out = out[:, :layer.orig_output_size]
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], layer.orig_output_size)
