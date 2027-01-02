#ifndef INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace fused_add_rms_norm_detail {

// Same as `native/cuda/ops/rms_norm/kernel.cuh`.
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
__device__ __forceinline__ int FusedAddRmsLastPow2(int n) {
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n - (n >> 1);
}
#endif

}  // namespace fused_add_rms_norm_detail

#if defined(WITH_MARS) || defined(WITH_METAX)
// 512-thread register-cached single-load FusedAddRmsNorm for dim <= 4096
// (480 threads active for dim=3840, 1 uint4/thread, 0 loops, 32B smem;
// 5.03 us vs 11.52 us on MetaX C550 #126!).
template <Device::Type kDev, typename TCompute, typename TData>
__global__ void FusedAddRmsNormCached512Kernel(TData* __restrict__ input,
                                               int64_t stride_input,
                                               TData* __restrict__ residual,
                                               int64_t stride_residual,
                                               const TData* __restrict__ weight,
                                               int dim_i, float epsilon) {
  auto* input_ptr = input + blockIdx.x * stride_input;
  auto* residual_ptr = residual + blockIdx.x * stride_residual;
  const int tid = static_cast<int>(threadIdx.x);  // 0..511
  const int nvec = dim_i / 8;                     // 480 for dim=3840

  float rf[8];
  float ss = 0.0f;
  uint4 wp = make_uint4(0u, 0u, 0u, 0u);
  if (tid < nvec) {
    auto* in_v = reinterpret_cast<uint4*>(input_ptr);
    auto* res_v = reinterpret_cast<uint4*>(residual_ptr);
    const uint4 ip = in_v[tid];
    const uint4 rp = res_v[tid];
    if (weight != nullptr) {
      wp = reinterpret_cast<const uint4*>(weight)[tid];
    }
    const auto* ie = reinterpret_cast<const TData*>(&ip);
    const auto* re = reinterpret_cast<const TData*>(&rp);
    uint4 out_r;
    auto* ore = reinterpret_cast<TData*>(&out_r);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sum_v = Caster<kDev>::template Cast<float>(ie[j]) +
                          Caster<kDev>::template Cast<float>(re[j]);
      const TData rb = Caster<kDev>::template Cast<TData>(sum_v);
      ore[j] = rb;
      rf[j] = Caster<kDev>::template Cast<float>(rb);
      ss = __fadd_rn(ss, __fmul_rn(rf[j], rf[j]));
    }
    res_v[tid] = out_r;
  }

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
  __shared__ float s_rms;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();

  if (tid == 0) {
    float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_wave[0], s_wave[1]),
                                    __fadd_rn(s_wave[2], s_wave[3])),
                          __fadd_rn(__fadd_rn(s_wave[4], s_wave[5]),
                                    __fadd_rn(s_wave[6], s_wave[7])));
    const float mean_factor =
        static_cast<float>(1.0 / static_cast<double>(dim_i));
    const float mean = __fmul_rn(tot, mean_factor);
    s_rms = static_cast<float>(Caster<kDev>::template Cast<TCompute>(
        rsqrtf(__fadd_rn(mean, epsilon))));
  }
  __syncthreads();

  if (tid < nvec) {
    const float rms_value = s_rms;
    const auto* we = reinterpret_cast<const TData*>(&wp);
    uint4 out_i;
    auto* oie = reinterpret_cast<TData*>(&out_i);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wv =
          weight != nullptr ? Caster<kDev>::template Cast<float>(we[j]) : 1.0f;
      oie[j] = Caster<kDev>::template Cast<TData>(
          __fmul_rn(__fmul_rn(rf[j], rms_value), wv));
    }
    reinterpret_cast<uint4*>(input_ptr)[tid] = out_i;
  }
}
#endif

template <unsigned int block_size, Device::Type kDev, typename TCompute,
          typename TData>
__global__ void FusedAddRmsNormKernel(TData* input, int64_t stride_input,
                                      TData* residual, int64_t stride_residual,
                                      const TData* __restrict__ weight,
                                      size_t dim, float epsilon) {
  auto input_ptr = input + blockIdx.x * stride_input;
  auto residual_ptr = residual + blockIdx.x * stride_residual;

#if defined(WITH_MARS) || defined(WITH_METAX)
  // Exact Mars/MetaX path: materialize residual = bf16(input + residual)
  // first, then normalize using ReduceContinuousKernel FP32 tree order +
  // wave-64 register butterfly (bit-exact neq=0 vs separate Add + RmsNorm
  // on Mars; verify strict 22/22 gate on MetaX where RmsNorm uses cub).
  if constexpr (kDev == Device::Type::kMars || kDev == Device::Type::kMetax) {
    if (sizeof(TData) == 2 && dim > 128 && (dim % 4) == 0 && block_size >= 64 &&
        dim <= 0x7fffffffULL) {
      const int tid = static_cast<int>(threadIdx.x);
      const int dim_i = static_cast<int>(dim);
      const int dim0 = dim_i / 4;
      const bool vec4 =
          ((reinterpret_cast<uintptr_t>(input_ptr) % 8) == 0) &&
          ((reinterpret_cast<uintptr_t>(residual_ptr) % 8) == 0) &&
          (weight == nullptr || (reinterpret_cast<uintptr_t>(weight) % 8) == 0);
      if (vec4) {
        auto* in_v = reinterpret_cast<uint2*>(input_ptr);
        auto* res_v = reinterpret_cast<uint2*>(residual_ptr);
        for (int i = tid; i < dim0; i += static_cast<int>(block_size)) {
          const uint2 ip = in_v[i];
          const uint2 rp = res_v[i];
          const auto* ie = reinterpret_cast<const TData*>(&ip);
          const auto* re = reinterpret_cast<const TData*>(&rp);
          uint2 out_r;
          auto* ore = reinterpret_cast<TData*>(&out_r);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float sum_v = Caster<kDev>::template Cast<float>(ie[j]) +
                                Caster<kDev>::template Cast<float>(re[j]);
            ore[j] = Caster<kDev>::template Cast<TData>(sum_v);
          }
          res_v[i] = out_r;
        }
      } else {
        for (size_t i = threadIdx.x; i < dim; i += block_size) {
          const float sum_v =
              Caster<kDev>::template Cast<float>(input_ptr[i]) +
              Caster<kDev>::template Cast<float>(residual_ptr[i]);
          residual_ptr[i] = Caster<kDev>::template Cast<TData>(sum_v);
        }
      }
      __syncthreads();

      const int total_rows = static_cast<int>(gridDim.x);
      const int max_num_threads = 512;
      const int dim0_pow2 =
          dim0 < max_num_threads
              ? fused_add_rms_norm_detail::FusedAddRmsLastPow2(dim0)
              : max_num_threads;
      const int dim1_pow2 =
          total_rows < max_num_threads
              ? fused_add_rms_norm_detail::FusedAddRmsLastPow2(total_rows)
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

      __shared__ float f_partial[512];
      __shared__ float f_next[512];
      __shared__ TCompute f_rms;

      for (int lane = tid; lane < block_width;
           lane += static_cast<int>(block_size)) {
        float value = 0.0f;
        if (vec4) {
          const auto* res_v = reinterpret_cast<const uint2*>(residual_ptr);
          for (int i = lane; i < dim0; i += block_width) {
            const uint2 pack = res_v[i];
            const auto* elems = reinterpret_cast<const TData*>(&pack);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float xv = Caster<kDev>::template Cast<float>(elems[j]);
              value = __fadd_rn(value, __fmul_rn(xv, xv));
            }
          }
        } else {
          for (int i = lane; i < dim0; i += block_width) {
            const size_t base = static_cast<size_t>(i) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float xv =
                  Caster<kDev>::template Cast<float>(residual_ptr[base + j]);
              value = __fadd_rn(value, __fmul_rn(xv, xv));
            }
          }
        }
        f_partial[lane] = value;
      }
      __syncthreads();

      int dim_x = block_width;
      if (dim_x > 64) {
        for (int offset = dim_x >> 1; offset >= 64; offset >>= 1) {
          for (int idx = tid; idx < offset;
               idx += static_cast<int>(block_size)) {
            f_partial[idx] = __fadd_rn(f_partial[idx], f_partial[idx + offset]);
          }
          __syncthreads();
        }
        dim_x = 64;
      }

      if (dim_x <= 64) {
        if (tid < 64) {
          float val = (tid < dim_x) ? f_partial[tid] : 0.0f;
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
          if (tid == 0) f_partial[0] = val;
        }
        __syncthreads();
      } else {
        for (int offset = 1; offset < dim_x; offset <<= 1) {
          for (int idx = tid; idx < dim_x;
               idx += static_cast<int>(block_size)) {
            const int src = idx + offset;
            const float other = (src < dim_x) ? f_partial[src] : f_partial[idx];
            f_next[idx] = __fadd_rn(f_partial[idx], other);
          }
          __syncthreads();
          for (int idx = tid; idx < dim_x;
               idx += static_cast<int>(block_size)) {
            f_partial[idx] = f_next[idx];
          }
          __syncthreads();
        }
      }

      if (tid == 0) {
        const float mean_factor =
            static_cast<float>(1.0 / static_cast<double>(dim_i));
        const float mean = __fmul_rn(f_partial[0], mean_factor);
        f_rms = Caster<kDev>::template Cast<TCompute>(
            rsqrtf(__fadd_rn(mean, epsilon)));
      }
      __syncthreads();

      const float rms_value = static_cast<float>(f_rms);
      if (vec4 && weight != nullptr) {
        const auto* res_v = reinterpret_cast<const uint2*>(residual_ptr);
        const auto* w_v = reinterpret_cast<const uint2*>(weight);
        auto* in_v = reinterpret_cast<uint2*>(input_ptr);
        for (int i = tid; i < dim0; i += static_cast<int>(block_size)) {
          const uint2 rp = res_v[i];
          const uint2 wp = w_v[i];
          const auto* re = reinterpret_cast<const TData*>(&rp);
          const auto* we = reinterpret_cast<const TData*>(&wp);
          uint2 out_i;
          auto* oie = reinterpret_cast<TData*>(&out_i);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xv = Caster<kDev>::template Cast<float>(re[j]);
            const float wv = Caster<kDev>::template Cast<float>(we[j]);
            oie[j] = Caster<kDev>::template Cast<TData>(
                __fmul_rn(__fmul_rn(xv, rms_value), wv));
          }
          in_v[i] = out_i;
        }
      } else {
        for (size_t i = threadIdx.x; i < dim; i += block_size) {
          const float xv = Caster<kDev>::template Cast<float>(residual_ptr[i]);
          const float wv = weight != nullptr
                               ? Caster<kDev>::template Cast<float>(weight[i])
                               : 1.0f;
          input_ptr[i] = Caster<kDev>::template Cast<TData>(
              __fmul_rn(__fmul_rn(xv, rms_value), wv));
        }
      }
      return;
    }
  }
#endif

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    TCompute sum_val = Caster<kDev>::template Cast<TCompute>(input_ptr[i]) +
                       Caster<kDev>::template Cast<TCompute>(residual_ptr[i]);
    residual_ptr[i] = Caster<kDev>::template Cast<TData>(sum_val);
  }

  TCompute sum_squared =
      fused_add_rms_norm_detail::SumSquared<block_size, kDev, TData, TCompute>(
          residual_ptr, dim);

  __shared__ TCompute rms;
  if (threadIdx.x == 0) {
    rms = Caster<kDev>::template Cast<TCompute>(rsqrtf(
        sum_squared / Caster<kDev>::template Cast<TCompute>(dim) + epsilon));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    TCompute value = Caster<kDev>::template Cast<TCompute>(residual_ptr[i]);
    value *= rms;
    if (weight != nullptr) {
      value *= Caster<kDev>::template Cast<TCompute>(weight[i]);
    }
    input_ptr[i] = Caster<kDev>::template Cast<TData>(value);
  }
}

}  // namespace infini::ops

#endif
