# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark vLLM's dense CUTLASS MXFP8 x MXFP4 GEMM."""

import argparse
from dataclasses import dataclass

import torch
import triton

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.qutlass_utils import to_blocked


@dataclass(frozen=True)
class Problem:
    m: int
    n: int
    k: int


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


def _make_inputs(problem: Problem, *, check: bool):
    torch.manual_seed(0)
    a = torch.randn(problem.m,
                    problem.k,
                    device="cuda",
                    dtype=torch.bfloat16)
    b = torch.randn(problem.n,
                    problem.k,
                    device="cuda",
                    dtype=torch.bfloat16)
    h = torch.eye(32, device="cuda", dtype=torch.bfloat16)

    a_dq, (a_q, a_scales) = _pseudoquant_mxfp8(a)
    b_q, b_scales = ops.fusedQuantizeMx(b, h, method="abs_max")
    a_scales_block = to_blocked(a_scales, backend="triton")
    b_scales_block = to_blocked(b_scales, backend="triton")

    if check:
        b_dq = _dequant_mxfp4(b_q, b_scales[:problem.n, :problem.k // 32])
        out_ref = a_dq.to(torch.float64) @ b_dq.transpose(-1, -2)
        out = ops.cutlass_mxfp8_mxfp4_mm(a_q, b_q, a_scales_block,
                                         b_scales_block)
        torch.testing.assert_close(out,
                                   out_ref.to(out.dtype),
                                   atol=0.5,
                                   rtol=0.05)

    return a, b, a_q, b_q, a_scales_block, b_scales_block


def _bench_ms(fn, warmup: int, rep: int) -> float:
    ms = triton.testing.do_bench(fn, warmup=warmup, rep=rep)
    return float(ms)


def _tflops(problem: Problem, ms: float) -> float:
    return 2.0 * problem.m * problem.n * problem.k * 1e-12 / (ms * 1e-3)


def run(problem: Problem, warmup: int, rep: int, check: bool) -> None:
    a, b, a_q, b_q, a_scales, b_scales = _make_inputs(problem, check=check)
    alpha = torch.tensor([1.0], device="cuda")
    hadamard = torch.eye(32, device="cuda", dtype=torch.bfloat16)

    def mxfp4_quantize_a():
        q, s = ops.fusedQuantizeMx(a, hadamard, method="abs_max")
        return q, to_blocked(s, backend="triton")

    def mxfp8_mxfp4_quantized():
        q, s = ops.mxfp8_quantize_cutlass_layout(a)
        return ops.cutlass_mxfp8_mxfp4_mm(q, b_q, s, b_scales)

    def mxfp4_mxfp4_quantized():
        q, s = mxfp4_quantize_a()
        return ops.matmul_mxf4_bf16_tn(q, b_q, s, b_scales, alpha)

    providers = {
        "bf16": lambda: torch.nn.functional.linear(a, b),
        "mxfp8xmxfp4": lambda: ops.cutlass_mxfp8_mxfp4_mm(
            a_q, b_q, a_scales, b_scales),
        "mxfp8xmxfp4+quant": mxfp8_mxfp4_quantized,
    }
    if hasattr(torch.ops, "_qutlass_C") and hasattr(torch.ops._qutlass_C,
                                                    "matmul_mxf4_bf16_tn"):
        # This is not an apples-to-apples input precision comparison because A
        # is MXFP8 for the new op, but it is the available in-env native MXFP4
        # dense baseline.
        a4_q, a4_s = ops.fusedQuantizeMx(a, hadamard, method="abs_max")
        a4_s = to_blocked(a4_s, backend="triton")
        providers["mxfp4xmxfp4"] = lambda: ops.matmul_mxf4_bf16_tn(
            a4_q, b_q, a4_s, b_scales, alpha)
        providers["mxfp4xmxfp4+quant"] = mxfp4_mxfp4_quantized

    print(f"M={problem.m} N={problem.n} K={problem.k}")
    for name, fn in providers.items():
        ms = _bench_ms(fn, warmup, rep)
        print(f"{name:14s} {ms:8.4f} ms  {_tflops(problem, ms):8.2f} TFLOP/s")


def parse_problem(spec: str) -> Problem:
    parts = spec.lower().replace("x", ",").split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("problem must be M,N,K")
    return Problem(*(int(part) for part in parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem",
                        type=parse_problem,
                        action="append",
                        default=None,
                        help="Problem as M,N,K. Can be passed multiple times.")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    problems = args.problem or [
        Problem(1, 4096, 4096),
        Problem(16, 4096, 4096),
        Problem(128, 4096, 4096),
        Problem(8192, 8960, 1536)
    ]
    for problem in problems:
        run(problem, args.warmup, args.rep, check=not args.no_check)


if __name__ == "__main__":
    main()
