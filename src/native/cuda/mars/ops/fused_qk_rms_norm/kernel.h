#ifndef INFINI_OPS_MARS_FUSED_QK_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_QK_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_qk_rms_norm/kernel.h"

namespace infini::ops::mars_fused_qk_detail {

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

// Single-wavefront (64-thread), single-read register-cached FusedQkRmsNorm:
// Zero shared mem, zero __syncthreads(), zero wasted blocks (exact nq + nkv).
template <typename T, int kVec>
__global__ void Wave64FusedQkRmsNormKernel(
    const T* __restrict__ q, std::int64_t sq0, std::int64_t sq1,
    const T* __restrict__ k, std::int64_t sk0, std::int64_t sk1,
    const T* __restrict__ qw, const T* __restrict__ kw, T* __restrict__ qo,
    std::int64_t sqo0, std::int64_t sqo1, T* __restrict__ ko, std::int64_t sko0,
    std::int64_t sko1, std::size_t nq, std::size_t dim, float eps) {
  const std::size_t h_lin = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok = static_cast<std::size_t>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int off = lane * kVec;

  const bool is_q = (h_lin < nq);
  const std::size_t h = is_q ? h_lin : (h_lin - nq);
  const T* x_ptr = is_q ? (q + tok * sq0 + h * sq1) : (k + tok * sk0 + h * sk1);
  const T* w_ptr = is_q ? qw : kw;
  T* y_ptr = is_q ? (qo + tok * sqo0 + h * sqo1) : (ko + tok * sko0 + h * sko1);

  float x_reg[kVec];
  float ss = 0.0f;
  if (off < static_cast<int>(dim)) {
    T x_raw[kVec];
    if constexpr (kVec == 8) {
      const uint4 u = *reinterpret_cast<const uint4*>(x_ptr + off);
      std::memcpy(x_raw, &u, 16);
    } else if constexpr (kVec == 4) {
      const uint2 u = *reinterpret_cast<const uint2*>(x_ptr + off);
      std::memcpy(x_raw, &u, 8);
    } else {
      const std::uint32_t u =
          *reinterpret_cast<const std::uint32_t*>(x_ptr + off);
      std::memcpy(x_raw, &u, 4);
    }
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      const float v =
          Caster<Device::Type::kMars>::template Cast<float>(x_raw[e]);
      x_reg[e] = v;
      ss = fmaf(v, v, ss);
    }
  }

  const float inv_rms = rsqrtf(Wave64Sum(ss) / static_cast<float>(dim) + eps);

  if (off < static_cast<int>(dim)) {
    T w_raw[kVec], y_raw[kVec];
    if constexpr (kVec == 8) {
      const uint4 uw = *reinterpret_cast<const uint4*>(w_ptr + off);
      std::memcpy(w_raw, &uw, 16);
    } else if constexpr (kVec == 4) {
      const uint2 uw = *reinterpret_cast<const uint2*>(w_ptr + off);
      std::memcpy(w_raw, &uw, 8);
    } else {
      const std::uint32_t uw =
          *reinterpret_cast<const std::uint32_t*>(w_ptr + off);
      std::memcpy(w_raw, &uw, 4);
    }
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      const float wv =
          Caster<Device::Type::kMars>::template Cast<float>(w_raw[e]);
      y_raw[e] = Caster<Device::Type::kMars>::template Cast<T>(x_reg[e] *
                                                               inv_rms * wv);
    }
    if constexpr (kVec == 8) {
      uint4 uy;
      std::memcpy(&uy, y_raw, 16);
      *reinterpret_cast<uint4*>(y_ptr + off) = uy;
    } else if constexpr (kVec == 4) {
      uint2 uy;
      std::memcpy(&uy, y_raw, 8);
      *reinterpret_cast<uint2*>(y_ptr + off) = uy;
    } else {
      std::uint32_t uy;
      std::memcpy(&uy, y_raw, 4);
      *reinterpret_cast<std::uint32_t*>(y_ptr + off) = uy;
    }
  }
}

// Multi-wavefront single-pass register-cached FusedQkRmsNorm for hidden-dim
// dual RMSNorms (e.g. dim=1536, 2560, 2816, 4096, 5376): each thread holds
// exactly 1 uint4 (8 elems) in registers, 1 memory read pass.
template <typename T, int kWaves>
__global__ void WaveNFusedQkRmsNormSinglePassKernel(
    const T* __restrict__ q, std::int64_t sq0, std::int64_t sq1,
    const T* __restrict__ k, std::int64_t sk0, std::int64_t sk1,
    const T* __restrict__ qw, const T* __restrict__ kw, T* __restrict__ qo,
    std::int64_t sqo0, std::int64_t sqo1, T* __restrict__ ko, std::int64_t sko0,
    std::int64_t sko1, std::size_t nq, std::size_t dim, float eps) {
  const std::size_t h_lin = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok = static_cast<std::size_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int off = tid * 8;

  const bool is_q = (h_lin < nq);
  const std::size_t h = is_q ? h_lin : (h_lin - nq);
  const T* x_ptr = is_q ? (q + tok * sq0 + h * sq1) : (k + tok * sk0 + h * sk1);
  const T* w_ptr = is_q ? qw : kw;
  T* y_ptr = is_q ? (qo + tok * sqo0 + h * sqo1) : (ko + tok * sko0 + h * sko1);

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

  const float ws = Wave64Sum(ss);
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
    const uint4 uw = *reinterpret_cast<const uint4*>(w_ptr + off);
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

}  // namespace infini::ops::mars_fused_qk_detail

namespace infini::ops {

template <>
class Operator<FusedQkRmsNorm, Device::Type::kMars>
    : public CudaFusedQkRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaFusedQkRmsNorm<Runtime<Device::Type::kMars>>::CudaFusedQkRmsNorm;

  void operator()(Tensor q, Tensor kv, Tensor q_weight, Tensor kv_weight,
                  float eps, Tensor q_output, Tensor kv_output) const override {
    const std::size_t tokens = q_shape_[0];
    const std::size_t nq = q_shape_[1];
    const std::size_t nkv = kv_shape_[1];
    const std::size_t dim = q_shape_[2];
    if (tokens == 0) return;

    const bool same_dim = (dim == kv_shape_[2]);
    if (same_dim &&
        (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16) &&
        q.stride(2) == 1 && kv.stride(2) == 1 && q_output.stride(2) == 1 &&
        kv_output.stride(2) == 1) {
      const std::int64_t sq0 = q.stride(0), sq1 = q.stride(1);
      const std::int64_t sk0 = kv.stride(0), sk1 = kv.stride(1);
      const std::int64_t sqo0 = q_output.stride(0), sqo1 = q_output.stride(1);
      const std::int64_t sko0 = kv_output.stride(0), sko1 = kv_output.stride(1);

      if (dim == 128 || dim == 256 || dim == 512) {
        const std::size_t vec = dim / 64;
        const std::uintptr_t mask = vec * 2 - 1;
        const bool aligned =
            ((reinterpret_cast<std::uintptr_t>(q.data()) & mask) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv.data()) & mask) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(q_weight.data()) & mask) ==
             0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv_weight.data()) & mask) ==
             0u) &&
            ((reinterpret_cast<std::uintptr_t>(q_output.data()) & mask) ==
             0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv_output.data()) & mask) ==
             0u) &&
            ((sq0 % vec) == 0) && ((sq1 % vec) == 0) && ((sk0 % vec) == 0) &&
            ((sk1 % vec) == 0) && ((sqo0 % vec) == 0) && ((sqo1 % vec) == 0) &&
            ((sko0 % vec) == 0) && ((sko1 % vec) == 0);
        if (aligned) {
          auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
              stream_ ? stream_ : nullptr);
          dim3 grid(static_cast<unsigned>(nq + nkv),
                    static_cast<unsigned>(tokens));
          DispatchFunc<ReducedFloatTypes>(
              {static_cast<int64_t>(q.dtype())},
              [&](auto list_tag) {
                using T =
                    TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
                const auto* qp = reinterpret_cast<const T*>(q.data());
                const auto* kp = reinterpret_cast<const T*>(kv.data());
                const auto* qwp = reinterpret_cast<const T*>(q_weight.data());
                const auto* kwp = reinterpret_cast<const T*>(kv_weight.data());
                auto* qop = reinterpret_cast<T*>(q_output.data());
                auto* kop = reinterpret_cast<T*>(kv_output.data());
                if (dim == 512) {
                  mars_fused_qk_detail::Wave64FusedQkRmsNormKernel<T, 8>
                      <<<grid, 64, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1, qwp,
                                                kwp, qop, sqo0, sqo1, kop, sko0,
                                                sko1, nq, dim, eps);
                } else if (dim == 256) {
                  mars_fused_qk_detail::Wave64FusedQkRmsNormKernel<T, 4>
                      <<<grid, 64, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1, qwp,
                                                kwp, qop, sqo0, sqo1, kop, sko0,
                                                sko1, nq, dim, eps);
                } else {
                  mars_fused_qk_detail::Wave64FusedQkRmsNormKernel<T, 2>
                      <<<grid, 64, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1, qwp,
                                                kwp, qop, sqo0, sqo1, kop, sko0,
                                                sko1, nq, dim, eps);
                }
              },
              "MarsWave64FusedQkRmsNorm");
          return;
        }
      } else if (dim > 512 && dim <= 5632 && (dim % 8 == 0)) {
        const bool align16 =
            ((reinterpret_cast<std::uintptr_t>(q.data()) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv.data()) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(q_weight.data()) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv_weight.data()) & 15u) ==
             0u) &&
            ((reinterpret_cast<std::uintptr_t>(q_output.data()) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(kv_output.data()) & 15u) ==
             0u) &&
            ((sq0 % 8) == 0) && ((sq1 % 8) == 0) && ((sk0 % 8) == 0) &&
            ((sk1 % 8) == 0) && ((sqo0 % 8) == 0) && ((sqo1 % 8) == 0) &&
            ((sko0 % 8) == 0) && ((sko1 % 8) == 0);
        if (align16) {
          auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
              stream_ ? stream_ : nullptr);
          dim3 grid(static_cast<unsigned>(nq + nkv),
                    static_cast<unsigned>(tokens));
          DispatchFunc<ReducedFloatTypes>(
              {static_cast<int64_t>(q.dtype())},
              [&](auto list_tag) {
                using T =
                    TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
                const auto* qp = reinterpret_cast<const T*>(q.data());
                const auto* kp = reinterpret_cast<const T*>(kv.data());
                const auto* qwp = reinterpret_cast<const T*>(q_weight.data());
                const auto* kwp = reinterpret_cast<const T*>(kv_weight.data());
                auto* qop = reinterpret_cast<T*>(q_output.data());
                auto* kop = reinterpret_cast<T*>(kv_output.data());
                if (dim <= 1536) {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            3>
                      <<<grid, 192, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                } else if (dim <= 2048) {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            4>
                      <<<grid, 256, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                } else if (dim <= 2560) {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            5>
                      <<<grid, 320, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                } else if (dim <= 3072) {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            6>
                      <<<grid, 384, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                } else if (dim <= 4096) {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            8>
                      <<<grid, 512, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                } else {
                  mars_fused_qk_detail::WaveNFusedQkRmsNormSinglePassKernel<T,
                                                                            11>
                      <<<grid, 704, 0, stream>>>(qp, sq0, sq1, kp, sk0, sk1,
                                                 qwp, kwp, qop, sqo0, sqo1, kop,
                                                 sko0, sko1, nq, dim, eps);
                }
              },
              "MarsWaveNFusedQkRmsNorm");
          return;
        }
      }
    }
    CudaFusedQkRmsNorm<Runtime<Device::Type::kMars>>::operator()(
        q, kv, q_weight, kv_weight, eps, q_output, kv_output);
  }
};

}  // namespace infini::ops

#endif
