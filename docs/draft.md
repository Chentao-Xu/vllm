# KDA Draft: MXFP8 x NVFP4 Dense W4A8 GEMM

## Task Contract

- Task: add a dense W4A8 GEMM entrypoint for `conda activate verl`'s vLLM build.
- Target kernel: `cutlass_mxfp8_nvfp4_mm(A, B, A_scales, B_scales, out_type)` where `A` is MXFP8 E4M3, `B` is packed NVFP4 E2M1, output is BF16.
- Target architecture: NVIDIA Blackwell SM120/SM121. SM100 is kept compile-compatible when CUTLASS supports it, but the user target is SM120.
- Baseline: existing untracked `cutlass_mxfp8_mxfp4_mm` implementation in this workspace and dequantized reference tests.
- Layout:
  - `A`: `[M, K]`, `torch.float8_e4m3fn`.
  - `B`: `[N, K // 2]`, packed FP4 bytes, `torch.uint8`.
  - `A_scales`: CUTLASS blocked MXFP8 scale layout, raw `uint8` storage for `ue8m0`.
  - `B_scales`: CUTLASS blocked NVFP4 scale layout, raw `uint8` storage for `ue4m3`.
  - Output: `[M, N]`, `torch.bfloat16`.
- Correctness: compare against dequantized MXFP8 and NVFP4 reference with relaxed FP4 tolerance.
- Validation command: `/root/miniconda3/envs/verl/bin/python -m pytest tests/kernels/quantization/test_cutlass_mxfp8_nvfp4.py`.
- Promotion criteria: Python op is registered, fake/meta shape works, CUDA path compiles, and representative SM120 correctness test passes.

## Candidate Plan

1. Add failing tests for the new op wrapper and fake shape.
2. Add C++ stable ABI schema and Python wrapper.
3. Add a CUTLASS entrypoint adapted from `mxfp8_mxfp4`, changing B to `nv_float4_t` and B scale type to `ue4m3`.
4. Add the new source file to the SM120 FP4 CMake source list.
5. Rebuild/install into `/root/miniconda3/envs/verl`, then run the focused tests.

## Evidence Log

- 2026-05-25: found existing sample files:
  - `csrc/libtorch_stable/quantization/fp4/mxfp8_mxfp4_scaled_mm_entry.cu`
  - `tests/kernels/quantization/test_cutlass_mxfp8_mxfp4.py`
  - `vllm/model_executor/layers/quantization/mxfp8_mxfp4.py`
