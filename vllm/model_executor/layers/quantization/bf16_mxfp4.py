# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
from vllm.model_executor.layers.quantization.my_mxfp4 import (
    mxfp4_quantize_with_scale_multiplier,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)


def _dequantize_mxfp4_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    from flashinfer import mxfp4_dequantize

    return mxfp4_dequantize(packed, scales).to(
        device=packed.device,
        dtype=torch.float32,
    )


def bf16_mxfp4_fallback_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scales: torch.Tensor,
) -> torch.Tensor:
    """Fallback W4A16 GEMM: dequant MXFP4 weight then run bf16 matmul."""
    weight = _dequantize_mxfp4_weight(b, b_scales).to(torch.bfloat16)
    return torch.mm(a.to(torch.bfloat16), weight.t())


class Bf16Mxfp4Config(QuantizationConfig):
    """Dense W4A16 config: bf16 activation, MXFP4 weight, bf16 output."""

    def __init__(
        self,
        ignored_layers: Optional[list[str]] = None,
        skip_with_substr: bool = False,
    ) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.skip_with_substr = skip_with_substr

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "bf16_mxfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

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
    def from_config(cls, config: dict[str, Any]) -> "Bf16Mxfp4Config":
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None)
        skip_with_substr = cls.get_from_keys_or(config,
                                                ["skip_with_substr"], False)
        if not ignored_layers:
            ignored_layers = cls.get_from_keys_or(config,
                                                  ["modules_to_not_convert"],
                                                  None)
        return cls(ignored_layers=ignored_layers,
                   skip_with_substr=skip_with_substr)

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> Optional[QuantizeMethodBase]:
        if isinstance(layer, LinearBase):
            if not (current_platform.has_device_capability(100)
                    or current_platform.has_device_capability(120)):
                return UnquantizedLinearMethod()
            if is_layer_skipped(prefix=prefix,
                                ignored_layers=self.ignored_layers,
                                fused_mapping=self.packed_modules_mapping,
                                skip_with_substr=self.skip_with_substr):
                return UnquantizedLinearMethod()
            return Bf16Mxfp4LinearMethod(self)
        return None


class Bf16Mxfp4LinearMethod(LinearMethodBase):

    def __init__(self, quant_config: Bf16Mxfp4Config):
        self.quant_config = quant_config
        self.group_size = 32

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
        if params_dtype != torch.bfloat16:
            raise ValueError("BF16xMXFP4 currently expects bf16 weights.")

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
        weight = layer.weight.data.contiguous()
        orig_n, orig_k = weight.shape
        pad_k = (-orig_k) % self.group_size
        if pad_k:
            weight = torch.nn.functional.pad(weight, (0, pad_k))
        qweight, weight_scale = mxfp4_quantize_with_scale_multiplier(weight, 1.0)
        dequant_weight = _dequantize_mxfp4_weight(
            qweight,
            weight_scale,
        ).to(torch.bfloat16)
        layer.weight = torch.nn.Parameter(dequant_weight.contiguous(),
                                          requires_grad=False)
        layer.orig_output_size = orig_n
        layer.orig_input_size = orig_k
        layer.padded_input_size = weight.shape[1]

    def apply(self,
              layer: torch.nn.Module,
              x: torch.Tensor,
              bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1]).to(torch.bfloat16)
        if x_2d.shape[-1] > layer.padded_input_size:
            raise RuntimeError(
                f"Input K={x_2d.shape[-1]} exceeds padded K="
                f"{layer.padded_input_size} for BF16xMXFP4 linear.")
        if x_2d.shape[-1] < layer.padded_input_size:
            x_2d = torch.nn.functional.pad(
                x_2d, (0, layer.padded_input_size - x_2d.shape[-1]))
        out = torch.mm(x_2d, layer.weight.t())
        out = out[:, :layer.orig_output_size]
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], layer.orig_output_size)
