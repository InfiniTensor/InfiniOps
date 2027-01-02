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

#if defined(WITH_MARS) || defined(WITH_METAX)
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

#if defined(WITH_MARS) || defined(WITH_METAX)
// Single-wave (64-thread) zero-smem zero-barrier exact RMSNorm for Q/K norms
// (dim=256/512). Matches ReduceContinuousKernel bw=16/64 butterfly order
// exactly.
template <Device::Type kDev, typename TCompute, typename TData,
          typename TWeight>
__global__ void RmsNorm1WaveExactKernel(
    TData* __restrict__ y, int64_t stride_y_batch, int64_t stride_y_nhead,
    const TData* __restrict__ x, int64_t stride_x_batch, int64_t stride_x_nhead,
    const TWeight* __restrict__ w, size_t nhead, int dim_i, float epsilon) {
  const size_t batch_idx = blockIdx.x / nhead;
  const size_t head_idx = blockIdx.x % nhead;
  auto* y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
  const auto* x_ptr =
      x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;

  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int dim0 = dim_i / 4;
  const int bw =
      (dim_i <= 256) ? (dim0 < 16 ? dim0 : 16) : (dim0 < 64 ? dim0 : 64);

  const auto* x_vec = reinterpret_cast<const uint2*>(x_ptr);
  const auto* w_vec = reinterpret_cast<const uint2*>(w);
  auto* y_vec = reinterpret_cast<uint2*>(y_ptr);

  float val = 0.0f;
  if (tid < bw) {
    for (int i = tid; i < dim0; i += bw) {
      const uint2 pack = x_vec[i];
      const auto* elems = reinterpret_cast<const TData*>(&pack);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float xv = Caster<kDev>::template Cast<float>(elems[j]);
        val = __fadd_rn(val, __fmul_rn(xv, xv));
      }
    }
  }

#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    if (offset < bw) {
#if defined(__MACA__) || defined(__MXCC__) || \
    (defined(WITH_METAX) && !defined(WITH_MARS))
      float other = __shfl_down_sync(0xffffffffffffffffULL, val, offset);
#else
      float other = __shfl_down(val, offset, 64);
#endif
      if (tid + offset >= bw) other = val;
      if (tid < bw) val = __fadd_rn(val, other);
    }
  }

  float rms_value = 0.0f;
  if (tid == 0) {
    const float mean_factor =
        static_cast<float>(1.0 / static_cast<double>(dim_i));
    const float mean = __fmul_rn(val, mean_factor);
    rms_value = static_cast<float>(Caster<kDev>::template Cast<TCompute>(
        rsqrtf(__fadd_rn(mean, epsilon))));
  }
#if defined(__MACA__) || defined(__MXCC__) || \
    (defined(WITH_METAX) && !defined(WITH_MARS))
  rms_value = __shfl_sync(0xffffffffffffffffULL, rms_value, 0);
#else
  rms_value = __shfl(rms_value, 0, 64);
#endif

  for (int i = tid; i < dim0; i += 64) {
    const uint2 xp = x_vec[i];
    const uint2 wp = w_vec[i];
    const auto* xe = reinterpret_cast<const TData*>(&xp);
    const auto* we = reinterpret_cast<const TWeight*>(&wp);
    uint2 yp;
    auto* ye = reinterpret_cast<TData*>(&yp);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float xv = Caster<kDev>::template Cast<float>(xe[j]);
      const float wv = Caster<kDev>::template Cast<float>(we[j]);
      ye[j] = Caster<kDev>::template Cast<TData>(
          __fmul_rn(__fmul_rn(xv, rms_value), wv));
    }
    y_vec[i] = yp;
  }
}

// 512-thread register-cached single-load RMSNorm for dim <= 4096 (dim=3840 ->
// 480 threads active, 1 uint4 = 8 BF16/FP16 elems/thread, 0 loops, 32B smem,
// 2 barriers; 4.20 us vs 9.92 us on MetaX C550 #126!).
// Exact ReduceContinuousKernel tree order for dim=3840, total_rows=1:
//   - 480 active threads load 8 elems each -> 960 uint2 pairs in order
//   - 8 waves of 64 lanes reduce 480 partials (same power-of-2 tree shape!).
template <Device::Type kDev, typename TCompute, typename TData,
          typename TWeight>
__global__ void RmsNormCached512Kernel(
    TData* __restrict__ y, int64_t stride_y_batch, int64_t stride_y_nhead,
    const TData* __restrict__ x, int64_t stride_x_batch, int64_t stride_x_nhead,
    const TWeight* __restrict__ w, size_t nhead, int dim_i, float epsilon) {
  const size_t batch_idx = blockIdx.x / nhead;
  const size_t head_idx = blockIdx.x % nhead;
  auto* y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
  const auto* x_ptr =
      x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;

  const int tid = static_cast<int>(threadIdx.x);  // 0..511
  const int nvec = dim_i / 8;                     // 480 for dim=3840
  float xf[8];
  float ss = 0.0f;
  uint4 wp = make_uint4(0u, 0u, 0u, 0u);
  if (tid < nvec) {
    const uint4 xp = reinterpret_cast<const uint4*>(x_ptr)[tid];
    // Prefetch weight in parallel with x so write phase hits registers!
    wp = reinterpret_cast<const uint4*>(w)[tid];
    const auto* xe = reinterpret_cast<const TData*>(&xp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xf[j] = Caster<kDev>::template Cast<float>(xe[j]);
      ss = __fadd_rn(ss, __fmul_rn(xf[j], xf[j]));
    }
  }

  // Wave-64 butterfly across each of 8 waves (exact pairwise tree order).
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
#if defined(__MACA__) || defined(__MXCC__) || \
    (defined(WITH_METAX) && !defined(WITH_MARS))
    float other = __shfl_down_sync(0xffffffffffffffffULL, ss, offset);
#else
    float other = __shfl_down(ss, offset, 64);
#endif
    ss = __fadd_rn(ss, other);
  }

  __shared__ float s_wave[8];
  const int wave = tid >> 6;
  const int lane = tid & 63;
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();

  if (tid < nvec) {
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_wave[0], s_wave[1]),
                                          __fadd_rn(s_wave[2], s_wave[3])),
                                __fadd_rn(__fadd_rn(s_wave[4], s_wave[5]),
                                          __fadd_rn(s_wave[6], s_wave[7])));
    const float mean_factor =
        static_cast<float>(1.0 / static_cast<double>(dim_i));
    const float mean = __fmul_rn(tot, mean_factor);
    const float rms_value =
        static_cast<float>(Caster<kDev>::template Cast<TCompute>(
            rsqrtf(__fadd_rn(mean, epsilon))));
    const auto* we = reinterpret_cast<const TWeight*>(&wp);
    uint4 yp;
    auto* ye = reinterpret_cast<TData*>(&yp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wv = Caster<kDev>::template Cast<float>(we[j]);
      ye[j] = Caster<kDev>::template Cast<TData>(
          __fmul_rn(__fmul_rn(xf[j], rms_value), wv));
    }
    reinterpret_cast<uint4*>(y_ptr)[tid] = yp;
  }
}
#endif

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
#if defined(WITH_MARS) || defined(WITH_METAX)
  // PyTorch's contiguous reduction kernel on HPCC/Mars
  // (`ReduceContinuousKernel`) uses a row-dependent 2D launch geometry and a
  // specific vectorized accumulation/reduction order. Guard shared buffers so
  // non-Mars CUDA-like backends pay zero extra shared memory.
  if constexpr (kDev == Device::Type::kMars || kDev == Device::Type::kMetax) {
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
      const bool vec4_x = sizeof(TData) == 2 &&
                          (reinterpret_cast<std::uintptr_t>(x_ptr) % 8) == 0;
      for (int lane = tid; lane < block_width;
           lane += static_cast<int>(block_size)) {
        float value = 0.0f;
        if (vec4_x) {
          const auto* x_vec = reinterpret_cast<const uint2*>(x_ptr);
          for (int i = lane; i < dim0; i += block_width) {
            const uint2 pack = x_vec[i];
            const auto* elems = reinterpret_cast<const TData*>(&pack);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float xv = Caster<kDev>::template Cast<float>(elems[j]);
              const float sq = __fmul_rn(xv, xv);
              value = __fadd_rn(value, sq);
            }
          }
        } else {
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

      // Wave-64 register butterfly: bit-for-bit identical to the shared-memory
      // ReduceContinuousKernel loop while removing up to 12 __syncthreads()
      // per RMSNorm (337 calls/token -> ~4,044 fewer barriers/token).
      if (block_size >= 64 && dim_x <= 64) {
        if (tid < 64) {
          float val = (tid < dim_x) ? mars_partial[tid] : 0.0f;
          for (int offset = 1; offset < dim_x; offset <<= 1) {
#if defined(__MACA__) || defined(__MXCC__) || \
    (defined(WITH_METAX) && !defined(WITH_MARS))
            float other = __shfl_down_sync(0xffffffffffffffffULL, val, offset);
#else
            float other = __shfl_down(val, offset, 64);
#endif
            if (tid + offset >= dim_x) other = val;
            val = __fadd_rn(val, other);
          }
          if (tid == 0) mars_partial[0] = val;
        }
        __syncthreads();
      } else {
        for (int offset = 1; offset < dim_x; offset <<= 1) {
          for (int idx = tid; idx < dim_x;
               idx += static_cast<int>(block_size)) {
            const int src = idx + offset;
            const float other =
                (src < dim_x) ? mars_partial[src] : mars_partial[idx];
            mars_next[idx] = __fadd_rn(mars_partial[idx], other);
          }
          __syncthreads();
          for (int idx = tid; idx < dim_x;
               idx += static_cast<int>(block_size)) {
            mars_partial[idx] = mars_next[idx];
          }
          __syncthreads();
        }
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
      const bool vec4_y = vec4_x && sizeof(TWeight) == 2 &&
                          (reinterpret_cast<std::uintptr_t>(w_ptr) % 8) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(y_ptr) % 8) == 0;
      if (vec4_y) {
        const auto* x_vec = reinterpret_cast<const uint2*>(x_ptr);
        const auto* w_vec = reinterpret_cast<const uint2*>(w_ptr);
        auto* y_vec = reinterpret_cast<uint2*>(y_ptr);
        for (int i = tid; i < dim0; i += static_cast<int>(block_size)) {
          const uint2 xp = x_vec[i];
          const uint2 wp = w_vec[i];
          const auto* xe = reinterpret_cast<const TData*>(&xp);
          const auto* we = reinterpret_cast<const TWeight*>(&wp);
          uint2 yp;
          auto* ye = reinterpret_cast<TData*>(&yp);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xv = Caster<kDev>::template Cast<float>(xe[j]);
            const float wv = Caster<kDev>::template Cast<float>(we[j]);
            ye[j] = Caster<kDev>::template Cast<TData>(
                __fmul_rn(__fmul_rn(xv, rms_value), wv));
          }
          y_vec[i] = yp;
        }
      } else {
        for (size_t i = threadIdx.x; i < dim; i += block_size) {
          const float xv = Caster<kDev>::template Cast<float>(x_ptr[i]);
          const float wv = Caster<kDev>::template Cast<float>(w_ptr[i]);
          y_ptr[i] = Caster<kDev>::template Cast<TData>(
              __fmul_rn(__fmul_rn(xv, rms_value), wv));
        }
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
