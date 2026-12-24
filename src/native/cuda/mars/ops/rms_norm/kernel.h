#ifndef INFINI_OPS_MARS_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops::mars_rmsnorm_detail {

__device__ __forceinline__ float Wave64Sum(float v) {
  v += __shfl_xor_sync(UINT64_MAX, v, 32, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 16, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 8, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 4, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 2, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 1, 64);
  return v;
}

template <typename T>
__device__ __forceinline__ void UnpackVec8(const uint4 u, float (&out)[8]) {
  if constexpr (std::is_same_v<T, __hpcc_bfloat16>) {
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
    out[4] = __uint_as_float(u.z << 16);
    out[5] = __uint_as_float(u.z & 0xFFFF0000u);
    out[6] = __uint_as_float(u.w << 16);
    out[7] = __uint_as_float(u.w & 0xFFFF0000u);
  } else {
    T raw[8];
    std::memcpy(raw, &u, 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      out[e] = Caster<Device::Type::kMars>::template Cast<float>(raw[e]);
    }
  }
}

template <typename T>
__device__ __forceinline__ void UnpackVec4(const uint2 u, float (&out)[4]) {
  if constexpr (std::is_same_v<T, __hpcc_bfloat16>) {
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
  } else {
    T raw[4];
    std::memcpy(raw, &u, 8);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      out[e] = Caster<Device::Type::kMars>::template Cast<float>(raw[e]);
    }
  }
}

// Single-wavefront (64-thread), single-read register-cached vectorized RMSNorm:
// Ideal for head_dim <= 512 (zero shared mem & zero __syncthreads()).
template <typename T, int kVec>
__global__ void Wave64RmsNormRegKernel(
    T* __restrict__ y, std::int64_t sy_b, std::int64_t sy_h,
    const T* __restrict__ x, std::int64_t sx_b, std::int64_t sx_h,
    const T* __restrict__ w, std::size_t nhead, std::size_t dim, float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b = (nhead == 1) ? row : (row / nhead);
  const std::size_t h = (nhead == 1) ? 0 : (row - b * nhead);
  const int lane = static_cast<int>(threadIdx.x);
  const int off = lane * kVec;

  const T* x_ptr = x + b * sx_b + h * sx_h;
  T* y_ptr = y + b * sy_b + h * sy_h;

  float x_reg[kVec];
  float ss = 0.0f;
  if (off < static_cast<int>(dim)) {
    if constexpr (kVec == 8) {
      const uint4 u = *reinterpret_cast<const uint4*>(x_ptr + off);
      UnpackVec8<T>(u, x_reg);
    } else {
      const uint2 u = *reinterpret_cast<const uint2*>(x_ptr + off);
      UnpackVec4<T>(u, x_reg);
    }
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      ss = fmaf(x_reg[e], x_reg[e], ss);
    }
  }

  const float inv_rms = rsqrtf(Wave64Sum(ss) / static_cast<float>(dim) + eps);

  if (off < static_cast<int>(dim)) {
    float w_reg[kVec];
    T y_raw[kVec];
    if constexpr (kVec == 8) {
      const uint4 u = *reinterpret_cast<const uint4*>(w + off);
      UnpackVec8<T>(u, w_reg);
    } else {
      const uint2 u = *reinterpret_cast<const uint2*>(w + off);
      UnpackVec4<T>(u, w_reg);
    }
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      y_raw[e] = Caster<Device::Type::kMars>::template Cast<T>(
          x_reg[e] * inv_rms * w_reg[e]);
    }
    if constexpr (kVec == 8) {
      uint4 u;
      std::memcpy(&u, y_raw, 16);
      *reinterpret_cast<uint4*>(y_ptr + off) = u;
    } else {
      uint2 u;
      std::memcpy(&u, y_raw, 8);
      *reinterpret_cast<uint2*>(y_ptr + off) = u;
    }
  }
}

// Multi-wavefront, SINGLE-READ single-iteration register-cached vectorized
// RMSNorm: Each thread holds exactly 1 uint4 (8 elems):
// - kWaves=3  (192 thr): exact fit for E2B dim=1536
// - kWaves=4  (256 thr): dim <= 2048
// - kWaves=5  (320 thr): exact fit for E4B dim=2560
// - kWaves=8  (512 thr): dim <= 4096
// - kWaves=11 (704 thr): fits 31B dim=5376 in 1 memory pass with 11 waves!
template <typename T, int kWaves>
__global__ void WaveNRmsNormSinglePassKernel(
    T* __restrict__ y, std::int64_t sy_b, std::int64_t sy_h,
    const T* __restrict__ x, std::int64_t sx_b, std::int64_t sx_h,
    const T* __restrict__ w, std::size_t nhead, std::size_t dim, float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b = (nhead == 1) ? row : (row / nhead);
  const std::size_t h = (nhead == 1) ? 0 : (row - b * nhead);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int off = tid * 8;

  const T* x_ptr = x + b * sx_b + h * sx_h;
  T* y_ptr = y + b * sy_b + h * sy_h;

  float x_reg[8];
  float ss = 0.0f;
  if (off < static_cast<int>(dim)) {
    const uint4 u = *reinterpret_cast<const uint4*>(x_ptr + off);
    UnpackVec8<T>(u, x_reg);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ss = fmaf(x_reg[e], x_reg[e], ss);
    }
  }

  float ws = Wave64Sum(ss);
  __shared__ float s_waves[kWaves];
  if (lane == 0) s_waves[wave] = ws;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < kWaves; ++i) total += s_waves[i];
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  if (off < static_cast<int>(dim)) {
    float w_reg[8];
    T y_raw[8];
    const uint4 uw = *reinterpret_cast<const uint4*>(w + off);
    UnpackVec8<T>(uw, w_reg);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y_raw[e] = Caster<Device::Type::kMars>::template Cast<T>(
          x_reg[e] * inv_rms * w_reg[e]);
    }
    uint4 uy;
    std::memcpy(&uy, y_raw, 16);
    *reinterpret_cast<uint4*>(y_ptr + off) = uy;
  }
}

template <typename T>
__global__ void Wave256RmsNormGenericVec8Kernel(
    T* __restrict__ y, std::int64_t sy_b, std::int64_t sy_h,
    const T* __restrict__ x, std::int64_t sx_b, std::int64_t sx_h,
    const T* __restrict__ w, std::size_t nhead, std::size_t dim, float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b = (nhead == 1) ? row : (row / nhead);
  const std::size_t h = (nhead == 1) ? 0 : (row - b * nhead);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const T* x_ptr = x + b * sx_b + h * sx_h;
  T* y_ptr = y + b * sy_b + h * sy_h;

  float ss = 0.0f;
  for (std::size_t off = static_cast<std::size_t>(tid) * 8; off < dim;
       off += 256 * 8) {
    float x_reg[8];
    const uint4 u = *reinterpret_cast<const uint4*>(x_ptr + off);
    UnpackVec8<T>(u, x_reg);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ss = fmaf(x_reg[e], x_reg[e], ss);
    }
  }

  float ws = Wave64Sum(ss);
  __shared__ float s_waves[4];
  if (lane == 0) s_waves[wave] = ws;
  __syncthreads();
  const float total = (s_waves[0] + s_waves[1]) + (s_waves[2] + s_waves[3]);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  for (std::size_t off = static_cast<std::size_t>(tid) * 8; off < dim;
       off += 256 * 8) {
    float x_reg[8], w_reg[8];
    T y_raw[8];
    const uint4 ux = *reinterpret_cast<const uint4*>(x_ptr + off);
    const uint4 uw = *reinterpret_cast<const uint4*>(w + off);
    UnpackVec8<T>(ux, x_reg);
    UnpackVec8<T>(uw, w_reg);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y_raw[e] = Caster<Device::Type::kMars>::template Cast<T>(
          x_reg[e] * inv_rms * w_reg[e]);
    }
    uint4 uy;
    std::memcpy(&uy, y_raw, 16);
    *reinterpret_cast<uint4*>(y_ptr + off) = uy;
  }
}

}  // namespace infini::ops::mars_rmsnorm_detail

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kMars>
    : public CudaRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaRmsNorm<Runtime<Device::Type::kMars>>::CudaRmsNorm;

  void operator()(const Tensor x, const Tensor weight, float epsilon,
                  Tensor y) const override {
    if (x.dtype() == weight.dtype() && x.dtype() == y.dtype() &&
        (x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat16) &&
        (x.ndim() == 2 || x.ndim() == 3) && x.stride(-1) == 1 &&
        y.stride(-1) == 1 && dim_ >= 64 && (dim_ % 4 == 0)) {
      const std::size_t nd = x.ndim();
      const std::size_t nhead = (nd == 3) ? x.size(1) : 1;
      const std::size_t batch = x.size(0);
      const std::int64_t sx_b = static_cast<std::int64_t>(x.stride(0));
      const std::int64_t sx_h =
          (nd == 3) ? static_cast<std::int64_t>(x.stride(1)) : 0;
      const std::int64_t sy_b = static_cast<std::int64_t>(y.stride(0));
      const std::int64_t sy_h =
          (nd == 3) ? static_cast<std::int64_t>(y.stride(1)) : 0;
      const bool align16 =
          (dim_ % 8 == 0) && (sx_b % 8 == 0) && (sx_h % 8 == 0) &&
          (sy_b % 8 == 0) && (sy_h % 8 == 0) &&
          ((reinterpret_cast<std::uintptr_t>(x.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(y.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(weight.data()) & 15u) == 0u);
      const bool align8 =
          (dim_ % 4 == 0) && (sx_b % 4 == 0) && (sx_h % 4 == 0) &&
          (sy_b % 4 == 0) && (sy_h % 4 == 0) &&
          ((reinterpret_cast<std::uintptr_t>(x.data()) & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(y.data()) & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(weight.data()) & 7u) == 0u);

      if (align16 || (align8 && dim_ <= 256)) {
        auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
            stream_ ? stream_ : nullptr);
        const unsigned grid = static_cast<unsigned>(batch * nhead);
        DispatchFunc<ReducedFloatTypes>(
            {static_cast<int64_t>(x.dtype())},
            [&](auto list_tag) {
              using T = TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
              auto* yp = reinterpret_cast<T*>(y.data());
              const auto* xp = reinterpret_cast<const T*>(x.data());
              const auto* wp = reinterpret_cast<const T*>(weight.data());
              if (dim_ <= 256 && align8) {
                mars_rmsnorm_detail::Wave64RmsNormRegKernel<T, 4>
                    <<<grid, 64, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                              wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 512) {
                mars_rmsnorm_detail::Wave64RmsNormRegKernel<T, 8>
                    <<<grid, 64, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                              wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 1536) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 3>
                    <<<grid, 192, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 2048) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 4>
                    <<<grid, 256, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 2560) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 5>
                    <<<grid, 320, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 3072) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 6>
                    <<<grid, 384, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 4096) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 8>
                    <<<grid, 512, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16 && dim_ <= 5632) {
                mars_rmsnorm_detail::WaveNRmsNormSinglePassKernel<T, 11>
                    <<<grid, 704, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              } else if (align16) {
                mars_rmsnorm_detail::Wave256RmsNormGenericVec8Kernel<T>
                    <<<grid, 256, 0, stream>>>(yp, sy_b, sy_h, xp, sx_b, sx_h,
                                               wp, nhead, dim_, epsilon);
              }
            },
            "MarsWaveRmsNorm");
        return;
      }
    }
    CudaRmsNorm<Runtime<Device::Type::kMars>>::operator()(x, weight, epsilon,
                                                          y);
  }
};

}  // namespace infini::ops

#endif
