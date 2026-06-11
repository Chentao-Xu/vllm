# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CUTLASS MXFP8 x MXFP4 dense GEMM entrypoint."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.mxfp8_mxfp4 import (
    Mxfp8Mxfp4Config,
    Mxfp8Mxfp4LinearMethod,
)
from vllm.model_executor.layers.quantization.qutlass_utils import to_blocked
from vllm.platforms import current_platform


def _write_rotation_manifest(tmp_path, kind=None):
    matrix_path = tmp_path / "rotation.safetensors"
    q, _ = torch.linalg.qr(torch.randn(32, 32))
    permutation = torch.arange(63, -1, -1)
    save_file(
        {
            "matrix": q.contiguous(),
            "permutation": permutation,
        },
        matrix_path,
    )
    manifest_path = tmp_path / "rotation.json"
    layer = {
        "width": 64,
        "matrix_file": matrix_path.name,
        "matrix_key": "matrix",
        "permutation_file": matrix_path.name,
        "permutation_key": "permutation",
    }
    if kind is not None:
        layer["kind"] = kind
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "quant_method": "mxfp8_mxfp4",
                "block_size": 32,
                "layers": {
                    "model.layers.0.mlp.gate_proj": layer
                },
            }
        )
    )
    return manifest_path, q, permutation


def test_vllm_rotation_uses_prefix_and_matches_shared_transform(
    tmp_path, monkeypatch
):
    manifest_path, q, permutation = _write_rotation_manifest(tmp_path)
    monkeypatch.setenv(
        "VLLM_MXFP8_MXFP4_ROTATION_MANIFEST", str(manifest_path)
    )
    method = Mxfp8Mxfp4LinearMethod(
        Mxfp8Mxfp4Config(),
        "thinker.model.layers.0.mlp.gate_proj",
    )
    x = torch.randn(3, 64)

    actual = method._apply_rotation(x)

    expected = x.index_select(-1, permutation)
    expected = (expected.view(3, 2, 32) @ q).reshape_as(x)
    torch.testing.assert_close(actual, expected)


def test_vllm_rotation_rejects_runtime_width_mismatch(tmp_path, monkeypatch):
    manifest_path, _, _ = _write_rotation_manifest(tmp_path)
    monkeypatch.setenv(
        "VLLM_MXFP8_MXFP4_ROTATION_MANIFEST", str(manifest_path)
    )
    method = Mxfp8Mxfp4LinearMethod(
        Mxfp8Mxfp4Config(),
        "model.layers.0.mlp.gate_proj",
    )

    with pytest.raises(ValueError, match="width"):
        method._apply_rotation(torch.randn(3, 96))


def test_vllm_none_rotation_returns_input(tmp_path, monkeypatch):
    manifest_path, _, _ = _write_rotation_manifest(tmp_path, kind="none")
    monkeypatch.setenv(
        "VLLM_MXFP8_MXFP4_ROTATION_MANIFEST", str(manifest_path)
    )
    method = Mxfp8Mxfp4LinearMethod(
        Mxfp8Mxfp4Config(),
        "model.layers.0.mlp.gate_proj",
    )
    x = torch.randn(3, 64)

    actual = method._apply_rotation(x)

    assert actual is x


def _pseudoquant_mxfp8(x: torch.Tensor):
    orig_shape = x.shape
    x_grouped = x.reshape(-1, 32)
    absmax = x_grouped.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(
        absmax > 0,
        torch.log2(absmax).floor().to(torch.uint8) - 8 + 128,
        128,
    ).view(torch.float8_e8m0fnu)
    x_q = torch.clamp(x_grouped / scales.to(x_grouped.dtype), -448.0,
                      448.0).to(torch.float8_e4m3fn)
    x_dq = x_q.to(x_grouped.dtype) * scales.to(x_grouped.dtype)
    return x_dq.reshape(orig_shape), (
        x_q.reshape(orig_shape),
        scales.reshape(orig_shape[:-1] + (orig_shape[-1] // 32, )),
    )


def _dequant_mxfp4(x_e2m1: torch.Tensor, x_e8m0: torch.Tensor) -> torch.Tensor:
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
        dtype=torch.float64,
        device=x_e2m1.device,
    )
    x_fp4 = grid[x_unpacked]
    scales = x_e8m0.to(torch.float64)
    return (x_fp4.unflatten(dim=-1, sizes=(-1, 32)) *
            scales[..., None]).flatten(start_dim=-2)


def test_cutlass_mxfp8_mxfp4_wrapper_exists() -> None:
    assert hasattr(ops, "cutlass_mxfp8_mxfp4_mm")


def test_cutlass_mxfp8_mxfp4_fake_shape() -> None:
    a = torch.empty((3, 128), device="meta", dtype=torch.float8_e4m3fn)
    b = torch.empty((256, 64), device="meta", dtype=torch.uint8)
    a_scales = torch.empty((3, 4), device="meta", dtype=torch.uint8)
    b_scales = torch.empty((256, 4), device="meta", dtype=torch.uint8)

    out = ops.cutlass_mxfp8_mxfp4_mm(a, b, a_scales, b_scales, torch.bfloat16)

    assert out.shape == (3, 256)
    assert out.dtype is torch.bfloat16


@torch.inference_mode()
def test_mxfp8_quantize_cutlass_layout_matches_reference() -> None:
    if not torch.cuda.is_available():
        return
    if not (current_platform.has_device_capability(100)
            or current_platform.has_device_capability(120)):
        return

    torch.manual_seed(0)
    x = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16)
    _, (q_ref, scales_ref) = _pseudoquant_mxfp8(x)
    q, scales = ops.mxfp8_quantize_cutlass_layout(x)

    assert q.equal(q_ref)
    assert scales.equal(to_blocked(scales_ref.view(torch.uint8), backend="triton"))


@torch.inference_mode()
def test_cutlass_mxfp8_mxfp4_matches_dequant_reference() -> None:
    if not torch.cuda.is_available():
        return
    if not (current_platform.has_device_capability(100)
            or current_platform.has_device_capability(120)):
        return

    torch.manual_seed(0)
    m, n, k = 4, 128, 128
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    h = torch.eye(32, device="cuda", dtype=torch.bfloat16)

    a_dq, (a_q, a_scales) = _pseudoquant_mxfp8(a)
    b_q, b_scales = ops.fusedQuantizeMx(b, h, method="abs_max")
    b_dq = _dequant_mxfp4(b_q, b_scales[:n, :k // 32])

    out_ref = a_dq.to(torch.float64) @ b_dq.transpose(-1, -2)
    out = ops.cutlass_mxfp8_mxfp4_mm(
        a_q,
        b_q,
        to_blocked(a_scales, backend="triton"),
        to_blocked(b_scales, backend="triton"),
    )

    torch.testing.assert_close(out, out_ref.to(out.dtype), atol=0.5, rtol=0.05)


@torch.inference_mode()
def test_mxfp8_mxfp4_dense_linear_method_runs() -> None:
    if not torch.cuda.is_available():
        return
    if not (current_platform.has_device_capability(100)
            or current_platform.has_device_capability(120)):
        return

    class DummyLayer(nn.Module):
        pass

    torch.manual_seed(0)
    m, n, k = 4, 128, 128
    layer = DummyLayer().cuda()
    layer.weight = nn.Parameter(torch.randn(n,
                                            k,
                                            device="cuda",
                                            dtype=torch.bfloat16),
                                requires_grad=False)
    method = Mxfp8Mxfp4LinearMethod(Mxfp8Mxfp4Config())
    method.process_weights_after_loading(layer)

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = method.apply(layer, x)
    torch.cuda.synchronize()

    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


@torch.inference_mode()
def test_mxfp8_mxfp4_dense_linear_method_matches_reference() -> None:
    if not torch.cuda.is_available():
        return
    if not (current_platform.has_device_capability(100)
            or current_platform.has_device_capability(120)):
        return

    class DummyLayer(nn.Module):
        pass

    torch.manual_seed(0)
    m, n, k = 4, 128, 128
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    layer = DummyLayer().cuda()
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)

    method = Mxfp8Mxfp4LinearMethod(Mxfp8Mxfp4Config())
    method.process_weights_after_loading(layer)

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x_dq, _ = _pseudoquant_mxfp8(x)
    h = torch.eye(32, device="cuda", dtype=torch.bfloat16)
    ref_qweight, ref_scale = ops.fusedQuantizeMx(weight, h, method="abs_max")
    assert layer.weight.equal(ref_qweight)
    assert layer.weight_scale.equal(
        to_blocked(ref_scale, backend="triton").view(torch.uint8))

    weight_dq = _dequant_mxfp4(ref_qweight, ref_scale[:n, :k // 32]) / 3.0
    ref = x_dq.to(torch.float64) @ weight_dq.transpose(-1, -2)
    out = method.apply(layer, x)

    torch.testing.assert_close(out, ref.to(out.dtype), atol=0.5, rtol=0.05)
