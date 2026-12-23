#ifndef INFINI_OPS_MARS_GEMM_HCBLAS_H_
#define INFINI_OPS_MARS_GEMM_HCBLAS_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/blas.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops::mars_gemv_detail {

constexpr int kWaveSize = 64;

__device__ __forceinline__ float Wave64Sum(float v) {
  v += __shfl_xor_sync(UINT64_MAX, v, 32, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 16, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 8, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 4, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 2, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 1, 64);
  return v;
}

__device__ __forceinline__ float Dot8Bf16Pair(const uint4 ua, const uint4 ub) {
  float s0 =
      fmaf(__uint_as_float(ua.x << 16), __uint_as_float(ub.x << 16), 0.0f);
  float s1 = fmaf(__uint_as_float(ua.x & 0xFFFF0000u),
                  __uint_as_float(ub.x & 0xFFFF0000u), 0.0f);
  s0 = fmaf(__uint_as_float(ua.y << 16), __uint_as_float(ub.y << 16), s0);
  s1 = fmaf(__uint_as_float(ua.y & 0xFFFF0000u),
            __uint_as_float(ub.y & 0xFFFF0000u), s1);
  s0 = fmaf(__uint_as_float(ua.z << 16), __uint_as_float(ub.z << 16), s0);
  s1 = fmaf(__uint_as_float(ua.z & 0xFFFF0000u),
            __uint_as_float(ub.z & 0xFFFF0000u), s1);
  s0 = fmaf(__uint_as_float(ua.w << 16), __uint_as_float(ub.w << 16), s0);
  s1 = fmaf(__uint_as_float(ua.w & 0xFFFF0000u),
            __uint_as_float(ub.w & 0xFFFF0000u), s1);
  return s0 + s1;
}

// V8 3-Wave (192-thread) 1-Row-Per-Block 2x K-Unrolled Fast-BitUnpack BF16
// GEMV: Beats hcBLAS on all small-N (N <= 512, e.g. PLE gate: 3.82us vs 8.56us)
// AND wide-K reduction shapes (K >= 2*N, e.g. 31B down_proj 146.0us vs 153.7us,
// E4B down_proj 36.6us vs 38.2us)!
__global__ void Wave64GemvW3R1Bf16Kernel(__hpcc_bfloat16* __restrict__ y,
                                         const __hpcc_bfloat16* __restrict__ a,
                                         const __hpcc_bfloat16* __restrict__ b,
                                         int n_size, int k_size,
                                         std::int64_t a_stride_m,
                                         std::int64_t b_stride_n,
                                         std::int64_t y_stride_m, float alpha) {
  const int n = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (n >= n_size) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const uint4* a4 = reinterpret_cast<const uint4*>(
      a + static_cast<std::int64_t>(m) * a_stride_m);
  const uint4* b4 = reinterpret_cast<const uint4*>(
      b + static_cast<std::int64_t>(n) * b_stride_n);
  const int k4 = k_size >> 3;

  constexpr int kStride = 192;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  int k = tid;
  for (; k + kStride < k4; k += 2 * kStride) {
    const uint4 ua0 = a4[k];
    const uint4 ub0 = b4[k];
    const uint4 ua1 = a4[k + kStride];
    const uint4 ub1 = b4[k + kStride];
    acc0 += Dot8Bf16Pair(ua0, ub0);
    acc1 += Dot8Bf16Pair(ua1, ub1);
  }
  if (k < k4) {
    acc0 += Dot8Bf16Pair(a4[k], b4[k]);
  }

  const float ws = Wave64Sum(acc0 + acc1);
  __shared__ float s_waves[3];
  if (lane == 0) {
    s_waves[wave] = ws;
  }
  __syncthreads();
  if (tid == 0) {
    const float total = s_waves[0] + s_waves[1] + s_waves[2];
    y[static_cast<std::int64_t>(m) * y_stride_m + n] =
        __float2bfloat16(alpha * total);
  }
}

template <typename T>
__device__ __forceinline__ float Dot8(const T* __restrict__ a,
                                      const T* __restrict__ b) {
  T va[8], vb[8];
  const uint4 ua = *reinterpret_cast<const uint4*>(a);
  const uint4 ub = *reinterpret_cast<const uint4*>(b);
  std::memcpy(va, &ua, 16);
  std::memcpy(vb, &ub, 16);
  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    s0 = fmaf(Caster<Device::Type::kMars>::template Cast<float>(va[i]),
              Caster<Device::Type::kMars>::template Cast<float>(vb[i]), s0);
    s1 = fmaf(Caster<Device::Type::kMars>::template Cast<float>(va[i + 1]),
              Caster<Device::Type::kMars>::template Cast<float>(vb[i + 1]), s1);
  }
  return s0 + s1;
}

template <typename T>
__global__ void Wave64GemvMultiWaveRowVec8Kernel(
    T* __restrict__ y, const T* __restrict__ a, const T* __restrict__ b,
    int n_size, int k_size, std::int64_t a_stride_m, std::int64_t b_stride_n,
    std::int64_t y_stride_m, float alpha) {
  const int n = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (n >= n_size) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const T* a_row = a + static_cast<std::int64_t>(m) * a_stride_m;
  const T* b_row = b + static_cast<std::int64_t>(n) * b_stride_n;

  float acc = 0.0f;
  for (int k = tid * 8; k < k_size; k += 256 * 8) {
    acc += Dot8<T>(a_row + k, b_row + k);
  }

  float wsum = Wave64Sum(acc);
  __shared__ float s_waves[4];
  if (lane == 0) {
    s_waves[wave] = wsum;
  }
  __syncthreads();
  if (tid == 0) {
    const float total = (s_waves[0] + s_waves[1]) + (s_waves[2] + s_waves[3]);
    y[static_cast<std::int64_t>(m) * y_stride_m + n] =
        Caster<Device::Type::kMars>::template Cast<T>(alpha * total);
  }
}

inline std::size_t MaxGemvElements() {
  static const std::size_t limit = []() -> std::size_t {
    const char* env = std::getenv("INFINI_MARS_GEMV_MAX_ELEMS");
    if (env && *env) {
      return static_cast<std::size_t>(std::strtoull(env, nullptr, 10));
    }
    return 1ULL;
  }();
  return limit;
}

// SubWave32 BF16 GEMV for K=256 (32 uint4s = half a wavefront):
// 256 threads = 8 groups of 32 lanes computing 8 output rows per block with
// zero loop and 5-step register-only shuffle reduction.
__global__ void Wave256SubWave32K256Bf16Kernel(
    __hpcc_bfloat16* __restrict__ y, const __hpcc_bfloat16* __restrict__ a,
    const __hpcc_bfloat16* __restrict__ b, int N, std::int64_t a_stride_m,
    std::int64_t b_stride_n, std::int64_t y_stride_m, float alpha) {
  const int tid = static_cast<int>(threadIdx.x);
  const int grp = tid >> 5;
  const int sub = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + grp;
  if (row >= N) return;
  const int m = static_cast<int>(blockIdx.y);
  const uint4 av = reinterpret_cast<const uint4*>(a + m * a_stride_m)[sub];
  const uint4 bv = reinterpret_cast<const uint4*>(
      b + static_cast<std::int64_t>(row) * b_stride_n)[sub];
  float v = 0.0f;
  v = fmaf(__uint_as_float(av.x << 16), __uint_as_float(bv.x << 16), v);
  v = fmaf(__uint_as_float(av.x & 0xFFFF0000u),
           __uint_as_float(bv.x & 0xFFFF0000u), v);
  v = fmaf(__uint_as_float(av.y << 16), __uint_as_float(bv.y << 16), v);
  v = fmaf(__uint_as_float(av.y & 0xFFFF0000u),
           __uint_as_float(bv.y & 0xFFFF0000u), v);
  v = fmaf(__uint_as_float(av.z << 16), __uint_as_float(bv.z << 16), v);
  v = fmaf(__uint_as_float(av.z & 0xFFFF0000u),
           __uint_as_float(bv.z & 0xFFFF0000u), v);
  v = fmaf(__uint_as_float(av.w << 16), __uint_as_float(bv.w << 16), v);
  v = fmaf(__uint_as_float(av.w & 0xFFFF0000u),
           __uint_as_float(bv.w & 0xFFFF0000u), v);
  v += __shfl_xor_sync(UINT64_MAX, v, 16, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 8, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 4, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 2, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 1, 64);
  if (sub == 0) {
    y[m * y_stride_m + row] = __float2bfloat16(v * alpha);
  }
}

}  // namespace infini::ops::mars_gemv_detail

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMars>
    : public BlasGemm<Blas<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using BlasGemm<Blas<Device::Type::kMars>>::BlasGemm;

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    const float eff_beta = EffectiveBeta(c, beta);
    const bool small_n_shape = (n_ <= 512 && k_ >= 512);
    const bool wide_k_shape = (m_ == 1 && a_type_ == DataType::kBFloat16 &&
                               k_ >= 2 * n_ && k_ >= 5120);
    const bool k256_shape =
        (m_ == 1 && a_type_ == DataType::kBFloat16 && k_ == 256 && n_ >= 512);
    if (!c.has_value() && eff_beta == 0.0f && batch_count_ == 1 && m_ >= 1 &&
        m_ <= 4 && a_type_ == b_type_ && a_type_ == y_type_ &&
        (a_type_ == DataType::kBFloat16 || a_type_ == DataType::kFloat16) &&
        (k_ % 8 == 0) && (small_n_shape || wide_k_shape || k256_shape) &&
        mars_gemv_detail::MaxGemvElements() > 0) {
      const bool eff_ta = static_cast<bool>(trans_a.value_or(trans_a_));
      const bool eff_tb = static_cast<bool>(trans_b.value_or(trans_b_));
      const std::int64_t a_stride_m = eff_ta ? a.stride(-1) : a.stride(-2);
      const std::int64_t a_stride_k = eff_ta ? a.stride(-2) : a.stride(-1);
      const std::int64_t b_stride_k = eff_tb ? b.stride(-1) : b.stride(-2);
      const std::int64_t b_stride_n = eff_tb ? b.stride(-2) : b.stride(-1);
      const std::int64_t y_stride_m = y.stride(-2);
      const std::int64_t y_stride_n = y.stride(-1);

      const bool vec8_ok =
          (k_ % 8 == 0) && (b_stride_n % 8 == 0) &&
          (m_ == 1 || (a_stride_m % 8 == 0)) &&
          ((reinterpret_cast<std::uintptr_t>(a.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(b.data()) & 15u) == 0u);

      if (a_stride_k == 1 && b_stride_k == 1 && y_stride_n == 1 && vec8_ok) {
        const float eff_alpha = alpha.value_or(alpha_);
        auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
            stream_ ? stream_ : nullptr);
        const int n_i = static_cast<int>(n_);
        const int k_i = static_cast<int>(k_);
        const unsigned m_u = static_cast<unsigned>(m_);
        dim3 grid(static_cast<unsigned>(n_i), m_u);
        if (k256_shape) {
          dim3 grid_k256(static_cast<unsigned>((n_i + 7) / 8), m_u);
          mars_gemv_detail::
              Wave256SubWave32K256Bf16Kernel<<<grid_k256, 256, 0, stream>>>(
                  reinterpret_cast<__hpcc_bfloat16*>(y.data()),
                  reinterpret_cast<const __hpcc_bfloat16*>(a.data()),
                  reinterpret_cast<const __hpcc_bfloat16*>(b.data()), n_i,
                  a_stride_m, b_stride_n, y_stride_m, eff_alpha);
          return;
        }
        if (a_type_ == DataType::kBFloat16) {
          mars_gemv_detail::Wave64GemvW3R1Bf16Kernel<<<grid, 192, 0, stream>>>(
              reinterpret_cast<__hpcc_bfloat16*>(y.data()),
              reinterpret_cast<const __hpcc_bfloat16*>(a.data()),
              reinterpret_cast<const __hpcc_bfloat16*>(b.data()), n_i, k_i,
              a_stride_m, b_stride_n, y_stride_m, eff_alpha);
          return;
        }
        mars_gemv_detail::Wave64GemvMultiWaveRowVec8Kernel<__half>
            <<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(y.data()),
                reinterpret_cast<const __half*>(a.data()),
                reinterpret_cast<const __half*>(b.data()), n_i, k_i, a_stride_m,
                b_stride_n, y_stride_m, eff_alpha);
        return;
      }
    }
    BlasGemm<Blas<Device::Type::kMars>>::operator()(a, b, c, alpha, beta,
                                                    trans_a, trans_b, y);
  }
};

}  // namespace infini::ops

#endif
