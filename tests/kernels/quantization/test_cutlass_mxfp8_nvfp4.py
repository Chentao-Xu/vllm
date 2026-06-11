# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CUTLASS MXFP8 x NVFP4 dense GEMM entrypoint."""

import torch

from vllm import _custom_ops as ops


def test_cutlass_mxfp8_nvfp4_wrapper_exists() -> None:
    assert hasattr(ops, "cutlass_mxfp8_nvfp4_mm")


def test_cutlass_mxfp8_nvfp4_fake_shape() -> None:
    a = torch.empty((3, 128), device="meta", dtype=torch.float8_e4m3fn)
    b = torch.empty((256, 64), device="meta", dtype=torch.uint8)
    a_scales = torch.empty((512,), device="meta", dtype=torch.uint8)
    b_scales = torch.empty((256, 8), device="meta", dtype=torch.uint8)

    out = ops.cutlass_mxfp8_nvfp4_mm(a, b, a_scales, b_scales, torch.bfloat16)

    assert out.shape == (3, 256)
    assert out.dtype is torch.bfloat16
