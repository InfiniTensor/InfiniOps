#ifndef INFINI_OPS_MOORE_FUSED_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_MOORE_FUSED_ADD_RMS_NORM_KERNEL_CUH_

#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>

#include "native/cuda/moore/caster.cuh"

namespace infini::ops::moore_fused_add_rms_norm_detail {

constexpr int kHiddenSize = 8192;
constexpr int kThreads = 1024;
constexpr int kValuesPerThread = kHiddenSize / kThreads;
constexpr int kPrefillThreads = kThreads / 2;

// Use the same 1024-lane summation order as the generic RMSNorm.
// Keep rounded residuals and weights in registers across the reduction.
static __global__ void Decode4096(__mt_bfloat16* input, ptrdiff_t xs,
                                  __mt_bfloat16* residual, ptrdiff_t rs,
                                  const __mt_bfloat16* weight,float eps) {
  using Reduce=cub::BlockReduce<float,kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv;
  auto* x=input+blockIdx.x*xs;
  auto* r=residual+blockIdx.x*rs;
  float v[4], w[4], sum=0;
#pragma unroll
  for(int j=0;j<4;++j){
    int i=threadIdx.x+j*kThreads;
    auto rounded=__float2bfloat16_rn(__bfloat162float(x[i])+__bfloat162float(r[i]));
    w[j]=__bfloat162float(weight[i]);
    v[j]=__bfloat162float(rounded);
    r[i]=rounded;
    sum+=v[j]*v[j];
  }
  const float total=Reduce(storage).Sum(sum);
  if(!threadIdx.x)inv=rsqrtf(total/4096.f+eps);
  __syncthreads();
#pragma unroll
  for(int j=0;j<4;++j)
    x[threadIdx.x+j*kThreads]=__float2bfloat16_rn((v[j]*inv)*w[j]);
}

struct alignas(16) ResidualPack {
  __mt_bfloat16 values[kValuesPerThread];
};

__device__ __forceinline__ ResidualPack LoadActivation(const ResidualPack* ptr) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  ResidualPack value;
  asm volatile(
      "LSU.LD.B128 %0, %1, _, 16, 1, 1, inner_persist=0, outer_persist=2, "
      "chrnt=l2_l3, slc=byp, persist=0, stride_add_first=0"
      : "=R"(value) : "R"(ptr));
  return value;
#else
  return *ptr;
#endif
}

template <int Width, int Threads>
static __global__ void RetainResidualBFloat16(
    ResidualPack* input, ptrdiff_t input_stride,
    ResidualPack* residual, ptrdiff_t residual_stride,
    const ResidualPack* weight, float epsilon) {
  using MooreCaster = Caster<Device::Type::kMoore>;
  constexpr int kRowPacks = Width / kValuesPerThread;
  static_assert(kRowPacks % Threads == 0 && kThreads % Threads == 0);
  constexpr int kPacksPerThread = kRowPacks / Threads;
  constexpr int kWarpSize = 32;
  using WarpReduce = cub::WarpReduce<float, kWarpSize>;
  __shared__ ResidualPack row[kRowPacks];
  __shared__ typename WarpReduce::TempStorage reduction[Threads / kWarpSize];
  __shared__ float warp_sums[kThreads / kWarpSize];
  __shared__ float inverse_rms;
  const int tid = threadIdx.x;
  ResidualPack sums[kPacksPerThread];
#pragma unroll
  for (int pack = 0; pack < kPacksPerThread; ++pack) {
    const int column = tid + pack * Threads;
    auto& residual_pack = residual[blockIdx.x * residual_stride + column];
    const auto x = LoadActivation(input + blockIdx.x * input_stride + column);
    const auto r = LoadActivation(&residual_pack);
    ResidualPack sum;
#pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
      sum.values[i] = MooreCaster::Cast<__mt_bfloat16>(
          MooreCaster::Cast<float>(x.values[i]) + MooreCaster::Cast<float>(r.values[i]));
    }
    sums[pack] = sum;
    residual_pack = sum;
    row[column] = sum;
  }
  __syncthreads();

  // Keep the original 1024 logical lanes and the same ordered warp reduction.
#pragma unroll
  for (int pack = 0; pack < kThreads / Threads; ++pack) {
    const int logical = tid + pack * Threads;
    float squared_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < Width / kThreads; ++i) {
      const int column = i * kThreads + logical;
      const float value = MooreCaster::Cast<float>(
          row[column / kValuesPerThread].values[column % kValuesPerThread]);
      squared_sum += value * value;
    }
    const float total = WarpReduce(reduction[tid / kWarpSize]).Sum(squared_sum);
    if (tid % kWarpSize == 0) warp_sums[logical / kWarpSize] = total;
  }
  __syncthreads();
  if (tid == 0) {
    float total = warp_sums[0];
#pragma unroll
    for (int i = 1; i < kThreads / kWarpSize; ++i) total += warp_sums[i];
    inverse_rms = rsqrtf(total / Width + epsilon);
  }
  __syncthreads();

#pragma unroll
  for (int pack = 0; pack < kPacksPerThread; ++pack) {
    const int column = tid + pack * Threads;
    const auto weights = weight[column];
    auto sum = sums[pack];
#pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
      const float normalized = MooreCaster::Cast<float>(sum.values[i]) * inverse_rms;
      sum.values[i] = MooreCaster::Cast<__mt_bfloat16>(
          normalized * MooreCaster::Cast<float>(weights.values[i]));
    }
    input[blockIdx.x * input_stride + column] = sum;
  }
}

template <bool PrefetchWeight>
static __global__ void RetainResidualBFloat16Decode(
    __mt_bfloat16* input, ptrdiff_t input_stride,
    __mt_bfloat16* residual, ptrdiff_t residual_stride,
    const __mt_bfloat16* weight, float epsilon) {
  auto* input_row = input + blockIdx.x * input_stride;
  auto* residual_row = residual + blockIdx.x * residual_stride;
  using MooreCaster = Caster<Device::Type::kMoore>;
  __shared__ ResidualPack weights[PrefetchWeight ? kThreads : 1];
  if constexpr (PrefetchWeight) {
    using Shared = __attribute__((address_space(3))) void*;
    using Global = __attribute__((address_space(1))) const void*;
    __musa_memcpy_g2s((Shared)(weights + threadIdx.x),
                      (Global)(weight + threadIdx.x * kValuesPerThread), 16, 128);
  }
  float sums[kValuesPerThread];
  float squared_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const int column = i * kThreads + threadIdx.x;
    const auto rounded = MooreCaster::Cast<__mt_bfloat16>(
        MooreCaster::Cast<float>(input_row[column]) +
        MooreCaster::Cast<float>(residual_row[column]));
    residual_row[column] = rounded;
    // Match the existing variance computed from the rounded residual.
    sums[i] = MooreCaster::Cast<float>(rounded);
    squared_sum += sums[i] * sums[i];
  }

  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ float inverse_rms;
  const float total = BlockReduce(reduction).Sum(squared_sum);
  if (threadIdx.x == 0) {
    inverse_rms = rsqrtf(total / kHiddenSize + epsilon);
  }
  if constexpr (PrefetchWeight) {
    __musa_memcpy_g2s_wait();
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const int column = i * kThreads + threadIdx.x;
    const float normalized = sums[i] * inverse_rms;
    const auto scale = PrefetchWeight
                           ? weights[column / kValuesPerThread].values[column % kValuesPerThread]
                           : weight[column];
    input_row[column] = MooreCaster::Cast<__mt_bfloat16>(
        normalized * MooreCaster::Cast<float>(scale));
  }
}

__global__ void RetainResidualBFloat16DecodeVector(
    ResidualPack* input, ptrdiff_t input_stride, ResidualPack* residual,
    ptrdiff_t residual_stride, const ResidualPack* weight, float epsilon);

}  // namespace infini::ops::moore_fused_add_rms_norm_detail

#endif
