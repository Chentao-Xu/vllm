/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Dense MXFP8 x FP4 block-scaled GEMM for SM120.
 *
 * CUTLASS 4.4 does not expose a mixed MXFP8(ue8m0) x NVFP4(ue4m3)
 * collective.  This entrypoint accepts FP4 e2m1-packed weights through the
 * NVFP4-named API, but the scale factors must use the mixed MX ue8m0 layout
 * required by KernelTmaWarpSpecializedMxf8f6f4Sm120.
 */

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include "libtorch_stable/dispatch_utils.h"
#include "libtorch_stable/torch_utils.h"

#include "cutlass_extensions/common.hpp"
#include "cutlass_extensions/torch_utils.hpp"

#include "cuda_vec_utils.cuh"
#include "cutlass/arch/arch.h"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"

#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>

using namespace cute;

namespace vllm::mxfp8_nvfp4 {

template <typename scalar_t>
__global__ void mxfp8_quantize_cutlass_layout_kernel(
    const scalar_t* __restrict__ input, __nv_fp8_e4m3* __restrict__ output,
    uint8_t* __restrict__ scales, int M, int K, int scale_cols,
    int padded_scale_cols) {
  int row = blockIdx.x;
  int scale_col = blockIdx.y;
  int lane = threadIdx.x;
  int base = row * K + scale_col * 32;

  float value = 0.0f;
  if (lane < 32) {
    value = static_cast<float>(input[base + lane]);
  }
  float abs_value = fabsf(value);

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    abs_value = fmaxf(abs_value, __shfl_down_sync(0xffffffff, abs_value, offset));
  }

  int scale_byte = 128;
  float scale = 1.0f;
  if (lane == 0) {
    if (abs_value > 0.0f) {
      int exponent = static_cast<int>(floorf(log2f(abs_value))) - 8 + 128;
      exponent = max(0, min(255, exponent));
      scale_byte = exponent;
    }

    int block_row = row / 128;
    int row_in_block = row % 128;
    int row_div_32 = row_in_block / 32;
    int row_mod_32 = row_in_block % 32;
    int col_tile = scale_col / 4;
    int col_in_tile = scale_col % 4;
    int output_block_stride = 128 * padded_scale_cols;
    int scale_offset = col_tile * 512 + block_row * output_block_stride +
                       row_mod_32 * 16 + row_div_32 * 4 + col_in_tile;
    scales[scale_offset] = static_cast<uint8_t>(scale_byte);
  }

  scale_byte = __shfl_sync(0xffffffff, scale_byte, 0);
  scale = exp2f(static_cast<float>(scale_byte - 127));

  if (lane < 32) {
    output[base + lane] = __nv_fp8_e4m3(value / scale);
  }
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor>
mxfp8_quantize_cutlass_layout(torch::stable::Tensor const& input) {
  STD_TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor.");
  STD_TORCH_CHECK(input.is_contiguous(), "input must be contiguous.");
  STD_TORCH_CHECK(input.dim() == 2, "input must be a 2D tensor.");
  STD_TORCH_CHECK(input.scalar_type() == torch::headeronly::ScalarType::Half ||
                      input.scalar_type() ==
                          torch::headeronly::ScalarType::BFloat16,
                  "input must be float16 or bfloat16.");
  int64_t M64 = input.size(0);
  int64_t K64 = input.size(1);
  STD_TORCH_CHECK(K64 % 32 == 0, "K must be divisible by 32.");
  STD_TORCH_CHECK(M64 <= std::numeric_limits<int>::max() &&
                      K64 <= std::numeric_limits<int>::max(),
                  "M and K must fit in int.");

  int M = static_cast<int>(M64);
  int K = static_cast<int>(K64);
  int scale_cols = K / 32;
  int padded_rows = ((M + 127) / 128) * 128;
  int padded_scale_cols = ((scale_cols + 3) / 4) * 4;

  auto device = input.device();
  torch::stable::Tensor output = torch::stable::empty(
      {M64, K64}, torch::headeronly::ScalarType::Float8_e4m3fn, std::nullopt,
      device);
  torch::stable::Tensor scales = torch::stable::empty(
      {static_cast<int64_t>(padded_rows) * padded_scale_cols},
      torch::headeronly::ScalarType::Byte, std::nullopt, device);

  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  auto stream = get_current_cuda_stream(input.get_device_index());
  cudaMemsetAsync(scales.data_ptr(), 0,
                  static_cast<size_t>(padded_rows) * padded_scale_cols,
                  stream);

  dim3 grid(M, scale_cols);
  dim3 block(32);
  VLLM_STABLE_DISPATCH_HALF_TYPES(input.scalar_type(),
                                  "mxfp8_quantize_cutlass_layout", [&] {
                                    using cuda_type =
                                        vllm::CUDATypeConverter<scalar_t>::Type;
                                    mxfp8_quantize_cutlass_layout_kernel<
                                        cuda_type><<<grid, block, 0, stream>>>(
                                        static_cast<cuda_type const*>(
                                            input.const_data_ptr()),
                                        static_cast<__nv_fp8_e4m3*>(
                                            output.data_ptr()),
                                        static_cast<uint8_t*>(scales.data_ptr()),
                                        M, K, scale_cols, padded_scale_cols);
                                  });
  return {output, scales};
}

template <typename ArchTag>
struct ArchConfig;

template <>
struct ArchConfig<cutlass::arch::Sm100> {
  using EpilogueOperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized1Sm;
  using MainloopSchedule =
      cutlass::gemm::KernelTmaWarpSpecialized1SmMxf8f6f4Sm100;
};

template <>
struct ArchConfig<cutlass::arch::Sm120> {
  using EpilogueOperatorClass = cutlass::arch::OpClassTensorOp;
  using EpilogueSchedule =
      cutlass::epilogue::collective::EpilogueScheduleAuto;
  using MainloopSchedule =
      cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120;
};

template <typename MmaTileShape, typename ClusterShape,
          typename PerSmTileShape_MNK, typename ArchTag>
struct Mxfp8Nvfp4Gemm {
  using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using LayoutATag = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 16;

  using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
  using LayoutBTag = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 128;

  using ElementC = cutlass::bfloat16_t;
  using ElementD = cutlass::bfloat16_t;
  using LayoutCTag = cutlass::layout::RowMajor;
  using LayoutDTag = cutlass::layout::RowMajor;
  static constexpr int AlignmentC = 8;
  static constexpr int AlignmentD = 8;

  using ElementAccumulator = float;
  using ElementCompute = float;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using EpilogueOperatorClass =
      typename ArchConfig<ArchTag>::EpilogueOperatorClass;
  using EpilogueSchedule = typename ArchConfig<ArchTag>::EpilogueSchedule;
  using MainloopSchedule = typename ArchConfig<ArchTag>::MainloopSchedule;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, EpilogueOperatorClass, PerSmTileShape_MNK, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator, ElementCompute, ElementC, LayoutCTag, AlignmentC,
          ElementD, LayoutDTag, AlignmentD, EpilogueSchedule>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementA, LayoutATag, AlignmentA, ElementB,
          LayoutBTag, AlignmentB, ElementAccumulator, MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          MainloopSchedule>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                           CollectiveMainloop,
                                           CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename Gemm>
typename Gemm::Arguments mxfp8_nvfp4_args(
    torch::stable::Tensor& D, const torch::stable::Tensor& A,
    const torch::stable::Tensor& B, const torch::stable::Tensor& A_sf,
    const torch::stable::Tensor& B_sf, int M, int N, int K) {
  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementD = typename Gemm::ElementD;
  using ElementSFA = cutlass::float_ue8m0_t;
  using ElementSFB = cutlass::float_ue8m0_t;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using Sm1xxBlkScaledConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

  auto stride_A =
      cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
  auto stride_B =
      cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
  auto stride_D =
      cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

  auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
      cute::make_shape(M, N, K, 1));
  auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      cute::make_shape(M, N, K, 1));

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {static_cast<ElementA const*>(A.const_data_ptr()), stride_A,
       static_cast<ElementB const*>(B.const_data_ptr()), stride_B,
       static_cast<ElementSFA const*>(A_sf.const_data_ptr()), layout_SFA,
       static_cast<ElementSFB const*>(B_sf.const_data_ptr()), layout_SFB},
      {{},
       static_cast<ElementD const*>(D.const_data_ptr()),
       stride_D,
       static_cast<ElementD*>(D.data_ptr()),
       stride_D}};

  auto& fusion_args = arguments.epilogue.thread;
  fusion_args.alpha = 1.0f;
  fusion_args.beta = 0.0f;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  return arguments;
}

template <typename Gemm>
void run_mxfp8_nvfp4_gemm(torch::stable::Tensor& D,
                          const torch::stable::Tensor& A,
                          const torch::stable::Tensor& B,
                          const torch::stable::Tensor& A_sf,
                          const torch::stable::Tensor& B_sf, int M, int N,
                          int K) {
  Gemm gemm;
  auto arguments = mxfp8_nvfp4_args<Gemm>(D, A, B, A_sf, B_sf, M, N, K);
  size_t workspace_size = Gemm::get_workspace_size(arguments);

  torch::stable::Tensor workspace = torch::stable::empty(
      {static_cast<int64_t>(workspace_size)},
      torch::headeronly::ScalarType::Byte, std::nullopt, A.device());

  const torch::stable::accelerator::DeviceGuard device_guard(
      A.get_device_index());
  auto stream = get_current_cuda_stream(A.get_device_index());
  void* workspace_ptr = workspace_size == 0 ? nullptr : workspace.data_ptr();

  CUTLASS_CHECK(gemm.can_implement(arguments));
  CUTLASS_CHECK(gemm.initialize(arguments, workspace_ptr, stream));
  CUTLASS_CHECK(gemm.run(arguments, workspace_ptr, stream));
}

#if (defined ENABLE_NVFP4_SM100 && ENABLE_NVFP4_SM100) || \
    (defined ENABLE_NVFP4_SM120 && ENABLE_NVFP4_SM120)
constexpr auto MXFP8_DTYPE = torch::headeronly::ScalarType::Float8_e4m3fn;
constexpr auto NVFP4_PACKED_DTYPE = torch::headeronly::ScalarType::Byte;
constexpr auto MX_SCALE_DTYPE = torch::headeronly::ScalarType::Byte;
#endif

#define CHECK_TYPE(x, st, m)             \
  STD_TORCH_CHECK(x.scalar_type() == st, \
                  ": Inconsistency of torch::stable::Tensor type:", m)
#define CHECK_TH_CUDA(x, m) \
  STD_TORCH_CHECK(x.is_cuda(), m, ": must be a CUDA tensor.")
#define CHECK_CONTIGUOUS(x, m) \
  STD_TORCH_CHECK(x.is_contiguous(), m, ": must be contiguous.")
#define CHECK_INPUT(x, st, m) \
  CHECK_TH_CUDA(x, m);        \
  CHECK_CONTIGUOUS(x, m);     \
  CHECK_TYPE(x, st, m)

torch::stable::Tensor cutlass_mxfp8_nvfp4_mm(
    const torch::stable::Tensor& A, const torch::stable::Tensor& B,
    const torch::stable::Tensor& A_scales,
    const torch::stable::Tensor& B_scales,
    std::optional<torch::headeronly::ScalarType> const& maybe_out_type) {
#if (defined ENABLE_NVFP4_SM100 && ENABLE_NVFP4_SM100) || \
    (defined ENABLE_NVFP4_SM120 && ENABLE_NVFP4_SM120)
  CHECK_INPUT(A, MXFP8_DTYPE, "A");
  CHECK_INPUT(B, NVFP4_PACKED_DTYPE, "B");
  CHECK_INPUT(A_scales, MX_SCALE_DTYPE, "A_scales");
  CHECK_INPUT(B_scales, MX_SCALE_DTYPE, "B_scales");
  STD_TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor.");
  STD_TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor.");

  auto out_type = maybe_out_type.value_or(
      torch::headeronly::ScalarType::BFloat16);
  STD_TORCH_CHECK(out_type == torch::headeronly::ScalarType::BFloat16,
                  "cutlass_mxfp8_nvfp4_mm only supports bfloat16 output.");

  const int64_t M64 = A.size(0);
  const int64_t K64 = A.size(1);
  const int64_t N64 = B.size(0);
  STD_TORCH_CHECK(B.size(1) * 2 == K64,
                  "B must have shape [N, K // 2] for packed NVFP4 weights.");
  STD_TORCH_CHECK(K64 % 128 == 0, "K must be divisible by 128.");
  STD_TORCH_CHECK(N64 % 128 == 0, "N must be divisible by 128.");
  STD_TORCH_CHECK(M64 > 0 && N64 > 0 && K64 > 0,
                  "M, N, and K must be positive.");
  STD_TORCH_CHECK(M64 <= std::numeric_limits<int>::max() &&
                      N64 <= std::numeric_limits<int>::max() &&
                      K64 <= std::numeric_limits<int>::max(),
                  "M, N, and K must fit in int.");

  const torch::stable::accelerator::DeviceGuard device_guard(
      A.get_device_index());
  torch::stable::Tensor D = torch::stable::empty(
      {M64, N64}, torch::headeronly::ScalarType::BFloat16, std::nullopt,
      A.device());

  int version_num = get_sm_version_num();
  using MmaTileShape = Shape<_128, _128, _128>;
  using ClusterShape = Shape<_1, _1, _1>;
  using PerSmTileShape_MNK = Shape<_128, _128, _128>;
  if (version_num == 100) {
#if defined ENABLE_NVFP4_SM100 && ENABLE_NVFP4_SM100
    using Sm100ClusterShape = Shape<_4, _4, _1>;
    using Gemm = typename Mxfp8Nvfp4Gemm<
        MmaTileShape, Sm100ClusterShape, PerSmTileShape_MNK,
        cutlass::arch::Sm100>::Gemm;
    run_mxfp8_nvfp4_gemm<Gemm>(D, A, B, A_scales, B_scales,
                               static_cast<int>(M64), static_cast<int>(N64),
                               static_cast<int>(K64));
#else
    STD_TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "cutlass_mxfp8_nvfp4_mm was not compiled for SM100 in this build.");
#endif
  } else if (version_num == 120 || version_num == 121) {
#if defined ENABLE_NVFP4_SM120 && ENABLE_NVFP4_SM120
    using Gemm = typename Mxfp8Nvfp4Gemm<
        MmaTileShape, ClusterShape, PerSmTileShape_MNK,
        cutlass::arch::Sm120>::Gemm;
    run_mxfp8_nvfp4_gemm<Gemm>(D, A, B, A_scales, B_scales,
                               static_cast<int>(M64), static_cast<int>(N64),
                               static_cast<int>(K64));
#else
    STD_TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "cutlass_mxfp8_nvfp4_mm was not compiled for SM120 in this build.");
#endif
  } else {
    STD_TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "cutlass_mxfp8_nvfp4_mm currently supports SM100/SM120 only; got SM",
        version_num, ".");
  }
  return D;
#else
  STD_TORCH_CHECK_NOT_IMPLEMENTED(
      false,
      "No compiled cutlass_mxfp8_nvfp4_mm kernel; build vLLM with Blackwell "
      "block-scaled FP4 support (ENABLE_NVFP4_SM100/120) and CUDA 12.8+.");
#endif
}

}  // namespace vllm::mxfp8_nvfp4

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("cutlass_mxfp8_nvfp4_mm",
         TORCH_BOX(&vllm::mxfp8_nvfp4::cutlass_mxfp8_nvfp4_mm));
}
