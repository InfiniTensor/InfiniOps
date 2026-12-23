#ifndef INFINI_OPS_CUDA_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

template <unsigned int block_size, Device::Type kDev, typename TData,
          typename TCompute>
__device__ __forceinline__ TCompute SumSquared(const TData* data_ptr,
                                               size_t count) {
  TCompute ss = 0;
  for (size_t i = threadIdx.x; i < count; i += block_size) {
    TCompute value = Caster<kDev>::template Cast<TCompute>(data_ptr[i]);
    ss += value * value;
  }
  using BlockReduce = cub::BlockReduce<TCompute, block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  return BlockReduce(temp_storage).Sum(ss);
}

}  // namespace

template <unsigned int block_size, Device::Type kDev, typename TCompute,
          typename TData, typename TWeight>
__global__ void RmsNormKernel(TData* __restrict__ y, int64_t stride_y_batch,
                              int64_t stride_y_nhead,
                              const TData* __restrict__ x,
                              int64_t stride_x_batch, int64_t stride_x_nhead,
                              const TWeight* __restrict__ w, size_t nhead,
                              size_t dim, float epsilon) {
  size_t batch_idx = blockIdx.x / nhead;
  size_t head_idx = blockIdx.x % nhead;

  auto y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
  auto x_ptr = x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;
  auto w_ptr = w;

  TCompute ss = SumSquared<block_size, kDev, TData, TCompute>(x_ptr, dim);

  __shared__ TCompute rms;
  if (threadIdx.x == 0) {
    rms = Caster<kDev>::template Cast<TCompute>(
        rsqrtf(ss / Caster<kDev>::template Cast<TCompute>(dim) + epsilon));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    y_ptr[i] = Caster<kDev>::template Cast<TData>(
        Caster<kDev>::template Cast<TCompute>(x_ptr[i]) *
        Caster<kDev>::template Cast<TCompute>(w_ptr[i]) * rms);
  }
}

// Requires 32-lane synchronized shuffles. Launch four rows per block.
template <Device::Type kDev, typename TData, typename TWeight>
__global__ void RmsNormRows128Kernel(
    TData* __restrict__ y, int64_t stride_y_batch, int64_t stride_y_nhead,
    const TData* __restrict__ x, int64_t stride_x_batch, int64_t stride_x_nhead,
    const TWeight* __restrict__ w, size_t nhead, size_t rows, float epsilon) {
  constexpr unsigned kWarp = 32;
  constexpr unsigned kRows = 4;
  const size_t row = size_t(blockIdx.x) * kRows + threadIdx.x / kWarp;
  if (row >= rows) return;
  const unsigned lane = threadIdx.x % kWarp;
  const size_t batch = row / nhead;
  const size_t head = row % nhead;
  const auto* src = x + batch * stride_x_batch + head * stride_x_nhead;
  auto* dst = y + batch * stride_y_batch + head * stride_y_nhead;
  float values[4];
  float sum = 0.0f;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] = Caster<kDev>::template Cast<float>(src[lane + i * kWarp]);
    sum += values[i] * values[i];
  }
#pragma unroll
  for (unsigned offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, offset, 32);
  const float inv =
      rsqrtf(__shfl_sync(0xffffffffu, sum, 0, 32) / 128.0f + epsilon);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const auto column = lane + i * kWarp;
    const float weight = Caster<kDev>::template Cast<float>(w[column]);
    dst[column] = Caster<kDev>::template Cast<TData>(values[i] * weight * inv);
  }
}

}  // namespace infini::ops

#endif
