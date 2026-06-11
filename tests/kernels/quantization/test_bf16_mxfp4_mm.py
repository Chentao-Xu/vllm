# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the BF16 fallback GEMM used by W4A16 MXFP4."""

import torch

from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.bf16_mxfp4 import (
    bf16_mxfp4_fallback_mm,
)
from vllm.model_executor.layers.quantization.my_mxfp4 import (
    mxfp4_quantize_with_scale_multiplier,
)


def test_bf16_mxfp4_quantization_config_registered() -> None:
    assert get_quantization_config("bf16_mxfp4").get_name() == "bf16_mxfp4"


@torch.inference_mode()
def test_bf16_mxfp4_fallback_mm_matches_dequant_reference() -> None:
    if not torch.cuda.is_available():
        return

    from flashinfer import mxfp4_dequantize

    torch.manual_seed(0)
    m, n, k = 4, 32, 64
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    b, b_scales = mxfp4_quantize_with_scale_multiplier(weight, 1.0)
    ref_weight = mxfp4_dequantize(b, b_scales).to(
        device=a.device,
        dtype=torch.float32,
    )
    ref = a.float() @ ref_weight.t()

    out = bf16_mxfp4_fallback_mm(a, b, b_scales)

    torch.testing.assert_close(out, ref.to(out.dtype), atol=0.25, rtol=0.05)
