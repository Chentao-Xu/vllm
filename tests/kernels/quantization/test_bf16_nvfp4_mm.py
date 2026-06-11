# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the BF16 fallback GEMM used by W4A16 NVFP4."""

import torch

from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.bf16_nvfp4 import (
    bf16_nvfp4_fallback_mm,
)


_FP4_GRID = torch.tensor(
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
)


def _quantize_nvfp4_unblocked(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    assert k % 16 == 0
    grid = _FP4_GRID.to(device=weight.device)
    grouped = weight.float().view(n, k // 16, 16)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(absmax / 6.0, min=1.0 / 512.0).to(torch.float8_e4m3fn)
    scaled = grouped / scale.to(torch.float32)
    idx = (scaled[..., None] - grid).abs().argmin(dim=-1).to(torch.uint8)
    packed = (idx[..., 0::2] | (idx[..., 1::2] << 4)).reshape(n, k // 2)
    return packed.contiguous(), scale.squeeze(-1).contiguous()


def _dequantize_nvfp4_unblocked(
    packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    n = packed.shape[0]
    k = packed.shape[1] * 2
    grid = _FP4_GRID.to(device=packed.device, dtype=torch.float32)
    unpacked = torch.stack([packed & 0x0F, (packed >> 4) & 0x0F],
                           dim=-1).reshape(n, k).to(torch.long)
    values = grid[unpacked].view(n, k // 16, 16)
    return (values * scales.to(torch.float32)[..., None]).reshape(n, k)


def test_bf16_nvfp4_quantization_config_registered() -> None:
    assert get_quantization_config("bf16_nvfp4").get_name() == "bf16_nvfp4"


@torch.inference_mode()
def test_bf16_nvfp4_fallback_mm_matches_dequant_reference() -> None:
    if not torch.cuda.is_available():
        return

    torch.manual_seed(0)
    m, n, k = 4, 32, 64
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    b, b_scales = _quantize_nvfp4_unblocked(weight)
    ref_weight = _dequantize_nvfp4_unblocked(b, b_scales)
    ref = a.float() @ ref_weight.t()

    out = bf16_nvfp4_fallback_mm(a, b, b_scales)

    torch.testing.assert_close(out, ref.to(out.dtype), atol=0.25, rtol=0.05)
