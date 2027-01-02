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

#if defined(WITH_MARS)
__device__ __forceinline__ int MarsLastPow2(int n) {
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n - (n >> 1);
}
#endif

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

  __shared__ TCompute rms;
#if defined(WITH_MARS)
  // PyTorch's contiguous reduction kernel on HPCC/Mars
  // (`ReduceContinuousKernel`) uses a row-dependent 2D launch geometry and a
  // specific vectorized accumulation/reduction order. Guard shared buffers so
  // non-Mars CUDA-like backends pay zero extra shared memory.
  if constexpr (kDev == Device::Type::kMars) {
    __shared__ float mars_partial[512];
    __shared__ float mars_next[512];
    const size_t total_rows_size = static_cast<size_t>(gridDim.x);
    if (dim > 128 && (dim % 4) == 0 && dim <= 0x7fffffffULL &&
        total_rows_size <= 0x7fffffffULL) {
      const int dim_i = static_cast<int>(dim);
      const int total_rows = static_cast<int>(total_rows_size);
      const int dim0 = dim_i / 4;
      const int max_num_threads = 512;
      const int dim0_pow2 =
          dim0 < max_num_threads ? MarsLastPow2(dim0) : max_num_threads;
      const int dim1_pow2 = total_rows < max_num_threads
                                ? MarsLastPow2(total_rows)
                                : max_num_threads;
      const bool split_warp = dim_i <= 256;
      int block_width = split_warp ? (dim0_pow2 < 16 ? dim0_pow2 : 16)
                                   : (dim0_pow2 < 64 ? dim0_pow2 : 64);
      int block_height = (max_num_threads / block_width) < dim1_pow2
                             ? (max_num_threads / block_width)
                             : dim1_pow2;
      block_width = (max_num_threads / block_height) < dim0_pow2
                        ? (max_num_threads / block_height)
                        : dim0_pow2;

      const int tid = static_cast<int>(threadIdx.x);
      for (int lane = tid; lane < block_width;
           lane += static_cast<int>(block_size)) {
        float value = 0.0f;
        for (int i = lane; i < dim0; i += block_width) {
          const size_t base = static_cast<size_t>(i) * 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xv =
                Caster<kDev>::template Cast<float>(x_ptr[base + j]);
            const float sq = __fmul_rn(xv, xv);
            value = __fadd_rn(value, sq);
          }
        }
        mars_partial[lane] = value;
      }
      __syncthreads();

      int dim_x = block_width;
      if (dim_x > 64) {
        for (int offset = dim_x >> 1; offset >= 64; offset >>= 1) {
          for (int idx = tid; idx < offset;
               idx += static_cast<int>(block_size)) {
            mars_partial[idx] =
                __fadd_rn(mars_partial[idx], mars_partial[idx + offset]);
          }
          __syncthreads();
        }
        dim_x = 64;
      }

      for (int offset = 1; offset < dim_x; offset <<= 1) {
        for (int idx = tid; idx < dim_x; idx += static_cast<int>(block_size)) {
          const int src = idx + offset;
          const float other =
              (src < dim_x) ? mars_partial[src] : mars_partial[idx];
          mars_next[idx] = __fadd_rn(mars_partial[idx], other);
        }
        __syncthreads();
        for (int idx = tid; idx < dim_x; idx += static_cast<int>(block_size)) {
          mars_partial[idx] = mars_next[idx];
        }
        __syncthreads();
      }

      if (tid == 0) {
        const float mean_factor =
            static_cast<float>(1.0 / static_cast<double>(dim_i));
        const float mean = __fmul_rn(mars_partial[0], mean_factor);
        const float mean_epsilon = __fadd_rn(mean, epsilon);
        rms = Caster<kDev>::template Cast<TCompute>(rsqrtf(mean_epsilon));
      }
      __syncthreads();

      const float rms_value = static_cast<float>(rms);
      for (size_t i = threadIdx.x; i < dim; i += block_size) {
        const float xv = Caster<kDev>::template Cast<float>(x_ptr[i]);
        const float wv = Caster<kDev>::template Cast<float>(w_ptr[i]);
        y_ptr[i] = Caster<kDev>::template Cast<TData>(
            __fmul_rn(__fmul_rn(xv, rms_value), wv));
      }
      return;
    }
  }
#endif

  TCompute ss = SumSquared<block_size, kDev, TData, TCompute>(x_ptr, dim);
  if (threadIdx.x == 0) {
    const TCompute mean_squared =
        ss / Caster<kDev>::template Cast<TCompute>(dim) + epsilon;
    rms = Caster<kDev>::template Cast<TCompute>(powf(mean_squared, -0.5F));
  }
  __syncthreads();

  // Match PyTorch Gemma4 RMSNorm: `(x * pow(mean_squared, -0.5)) * weight`.
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    y_ptr[i] = Caster<kDev>::template Cast<TData>(
        Caster<kDev>::template Cast<TCompute>(x_ptr[i]) * rms *
        Caster<kDev>::template Cast<TCompute>(w_ptr[i]));
  }
}

}  // namespace infini::ops

#endif
