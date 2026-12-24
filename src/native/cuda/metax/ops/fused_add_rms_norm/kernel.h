#ifndef INFINI_OPS_METAX_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops::metax_fused_add_rmsnorm_detail {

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
  if constexpr (std::is_same_v<T, __maca_bfloat16>) {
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
      out[e] = Caster<Device::Type::kMetax>::template Cast<float>(raw[e]);
    }
  }
}

template <typename T>
__global__ void Wave64FusedAddRmsNormRegKernel(T* __restrict__ input,
                                               std::int64_t s_in,
                                               T* __restrict__ residual,
                                               std::int64_t s_res,
                                               const T* __restrict__ weight,
                                               std::size_t dim, float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int off = lane * 8;

  T* in_ptr = input + row * s_in;
  T* res_ptr = residual + row * s_res;

  float r_reg[8];
  float ss = 0.0f;
  if (off < static_cast<int>(dim)) {
    float in_f[8], res_f[8];
    T out_res[8];
    const uint4 ui = *reinterpret_cast<const uint4*>(in_ptr + off);
    const uint4 ur = *reinterpret_cast<const uint4*>(res_ptr + off);
    UnpackVec8<T>(ui, in_f);
    UnpackVec8<T>(ur, res_f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const T s_t =
          Caster<Device::Type::kMetax>::template Cast<T>(in_f[e] + res_f[e]);
      out_res[e] = s_t;
      const float rv = Caster<Device::Type::kMetax>::template Cast<float>(s_t);
      r_reg[e] = rv;
      ss = fmaf(rv, rv, ss);
    }
    uint4 uo;
    std::memcpy(&uo, out_res, 16);
    *reinterpret_cast<uint4*>(res_ptr + off) = uo;
  }

  const float inv_rms = rsqrtf(Wave64Sum(ss) / static_cast<float>(dim) + eps);

  if (off < static_cast<int>(dim)) {
    T out_in[8];
    if (weight != nullptr) {
      float w_f[8];
      const uint4 uw = *reinterpret_cast<const uint4*>(weight + off);
      UnpackVec8<T>(uw, w_f);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] = Caster<Device::Type::kMetax>::template Cast<T>(
            r_reg[e] * inv_rms * w_f[e]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] =
            Caster<Device::Type::kMetax>::template Cast<T>(r_reg[e] * inv_rms);
      }
    }
    uint4 uo;
    std::memcpy(&uo, out_in, 16);
    *reinterpret_cast<uint4*>(in_ptr + off) = uo;
  }
}

template <typename T, int kWaves>
__global__ void WaveNFusedAddRmsNormSinglePassKernel(
    T* __restrict__ input, std::int64_t s_in, T* __restrict__ residual,
    std::int64_t s_res, const T* __restrict__ weight, std::size_t dim,
    float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int off = tid * 8;

  T* in_ptr = input + row * s_in;
  T* res_ptr = residual + row * s_res;

  float r_reg[8];
  float ss = 0.0f;
  if (off < static_cast<int>(dim)) {
    float in_f[8], res_f[8];
    T out_res[8];
    const uint4 ui = *reinterpret_cast<const uint4*>(in_ptr + off);
    const uint4 ur = *reinterpret_cast<const uint4*>(res_ptr + off);
    UnpackVec8<T>(ui, in_f);
    UnpackVec8<T>(ur, res_f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const T s_t =
          Caster<Device::Type::kMetax>::template Cast<T>(in_f[e] + res_f[e]);
      out_res[e] = s_t;
      const float rv = Caster<Device::Type::kMetax>::template Cast<float>(s_t);
      r_reg[e] = rv;
      ss = fmaf(rv, rv, ss);
    }
    uint4 uo;
    std::memcpy(&uo, out_res, 16);
    *reinterpret_cast<uint4*>(res_ptr + off) = uo;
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
    T out_in[8];
    if (weight != nullptr) {
      float w_f[8];
      const uint4 uw = *reinterpret_cast<const uint4*>(weight + off);
      UnpackVec8<T>(uw, w_f);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] = Caster<Device::Type::kMetax>::template Cast<T>(
            r_reg[e] * inv_rms * w_f[e]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] =
            Caster<Device::Type::kMetax>::template Cast<T>(r_reg[e] * inv_rms);
      }
    }
    uint4 uo;
    std::memcpy(&uo, out_in, 16);
    *reinterpret_cast<uint4*>(in_ptr + off) = uo;
  }
}

template <typename T>
__global__ void Wave256FusedAddRmsNormGenericVec8Kernel(
    T* __restrict__ input, std::int64_t s_in, T* __restrict__ residual,
    std::int64_t s_res, const T* __restrict__ weight, std::size_t dim,
    float eps) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;

  T* in_ptr = input + row * s_in;
  T* res_ptr = residual + row * s_res;

  float ss = 0.0f;
  for (std::size_t off = static_cast<std::size_t>(tid) * 8; off < dim;
       off += 256 * 8) {
    float in_f[8], res_f[8];
    T out_res[8];
    const uint4 ui = *reinterpret_cast<const uint4*>(in_ptr + off);
    const uint4 ur = *reinterpret_cast<const uint4*>(res_ptr + off);
    UnpackVec8<T>(ui, in_f);
    UnpackVec8<T>(ur, res_f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const T s_t =
          Caster<Device::Type::kMetax>::template Cast<T>(in_f[e] + res_f[e]);
      out_res[e] = s_t;
      const float rv = Caster<Device::Type::kMetax>::template Cast<float>(s_t);
      ss = fmaf(rv, rv, ss);
    }
    uint4 uo;
    std::memcpy(&uo, out_res, 16);
    *reinterpret_cast<uint4*>(res_ptr + off) = uo;
  }

  float ws = Wave64Sum(ss);
  __shared__ float s_waves[4];
  if (lane == 0) s_waves[wave] = ws;
  __syncthreads();
  const float total = (s_waves[0] + s_waves[1]) + (s_waves[2] + s_waves[3]);
  const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);

  for (std::size_t off = static_cast<std::size_t>(tid) * 8; off < dim;
       off += 256 * 8) {
    float res_f[8];
    T out_in[8];
    const uint4 ur = *reinterpret_cast<const uint4*>(res_ptr + off);
    UnpackVec8<T>(ur, res_f);
    if (weight != nullptr) {
      float w_f[8];
      const uint4 uw = *reinterpret_cast<const uint4*>(weight + off);
      UnpackVec8<T>(uw, w_f);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] = Caster<Device::Type::kMetax>::template Cast<T>(
            res_f[e] * inv_rms * w_f[e]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_in[e] =
            Caster<Device::Type::kMetax>::template Cast<T>(res_f[e] * inv_rms);
      }
    }
    uint4 uo;
    std::memcpy(&uo, out_in, 16);
    *reinterpret_cast<uint4*>(in_ptr + off) = uo;
  }
}

}  // namespace infini::ops::metax_fused_add_rmsnorm_detail

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaFusedAddRmsNorm<Runtime<Device::Type::kMetax>>::CudaFusedAddRmsNorm;

  void operator()(Tensor input, Tensor residual, std::optional<Tensor> weight,
                  float epsilon) const override {
    const std::size_t hidden_size = input.size(-1);
    const std::size_t num_tokens =
        (hidden_size > 0) ? (input.numel() / hidden_size) : 0;
    if ((input.dtype() == DataType::kBFloat16 ||
         input.dtype() == DataType::kFloat16) &&
        residual.dtype() == input.dtype() &&
        (!weight.has_value() || weight->dtype() == input.dtype()) &&
        input.stride(-1) == 1 && residual.stride(-1) == 1 &&
        (hidden_size % 8 == 0) && hidden_size >= 64) {
      const std::int64_t s_in =
          input.IsContiguous() ? static_cast<std::int64_t>(hidden_size)
                               : static_cast<std::int64_t>(input.stride(-2));
      const std::int64_t s_res =
          residual.IsContiguous()
              ? static_cast<std::int64_t>(hidden_size)
              : static_cast<std::int64_t>(residual.stride(-2));
      const bool aligned =
          (s_in % 8 == 0) && (s_res % 8 == 0) &&
          ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(residual.data()) & 15u) == 0u) &&
          (!weight.has_value() ||
           ((reinterpret_cast<std::uintptr_t>(weight->data()) & 15u) == 0u)) &&
          (input.IsContiguous() || input.ndim() == 2) &&
          (residual.IsContiguous() || residual.ndim() == 2);
      if (aligned && num_tokens > 0) {
        auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
            stream_ ? stream_ : nullptr);
        const unsigned grid = static_cast<unsigned>(num_tokens);
        DispatchFunc<ReducedFloatTypes>(
            {static_cast<int64_t>(input.dtype())},
            [&](auto list_tag) {
              using T = TypeMapType<Device::Type::kMetax, ListGet<0>(list_tag)>;
              auto* ip = reinterpret_cast<T*>(input.data());
              auto* rp = reinterpret_cast<T*>(residual.data());
              const auto* wp = weight.has_value()
                                   ? reinterpret_cast<const T*>(weight->data())
                                   : nullptr;
              if (hidden_size <= 512) {
                metax_fused_add_rmsnorm_detail::Wave64FusedAddRmsNormRegKernel<
                    T><<<grid, 64, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                                hidden_size, epsilon);
              } else if (hidden_size <= 1536) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 3>
                    <<<grid, 192, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else if (hidden_size <= 2048) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 4>
                    <<<grid, 256, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else if (hidden_size <= 2560) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 5>
                    <<<grid, 320, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else if (hidden_size <= 3072) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 6>
                    <<<grid, 384, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else if (hidden_size <= 4096) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 8>
                    <<<grid, 512, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else if (hidden_size <= 5632) {
                metax_fused_add_rmsnorm_detail::
                    WaveNFusedAddRmsNormSinglePassKernel<T, 11>
                    <<<grid, 704, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              } else {
                metax_fused_add_rmsnorm_detail::
                    Wave256FusedAddRmsNormGenericVec8Kernel<T>
                    <<<grid, 256, 0, stream>>>(ip, s_in, rp, s_res, wp,
                                               hidden_size, epsilon);
              }
            },
            "MetaxWaveFusedAddRmsNorm");
        return;
      }
    }
    CudaFusedAddRmsNorm<Runtime<Device::Type::kMetax>>::operator()(
        input, residual, weight, epsilon);
  }
};

}  // namespace infini::ops

#endif
