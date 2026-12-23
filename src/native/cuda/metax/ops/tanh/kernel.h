#ifndef INFINI_OPS_METAX_TANH_KERNEL_H_
#define INFINI_OPS_METAX_TANH_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "base/tanh.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_tanh_detail {

struct Layout {
  std::int64_t ndim = 0;
  std::int64_t shape[16]{};
  std::int64_t input_strides[16]{};
  std::int64_t out_strides[16]{};
  bool contiguous = false;
};

template <typename T>
__global__ void TanhContiguousVec8Kernel(T* __restrict__ out,
                                         const T* __restrict__ input,
                                         std::size_t vec_count) {
  const auto start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const auto* in4 = reinterpret_cast<const uint4*>(input);
  auto* out4 = reinterpret_cast<uint4*>(out);
  for (std::size_t i = start; i < vec_count; i += step) {
    T in_raw[8], out_raw[8];
    const uint4 u = in4[i];
    std::memcpy(in_raw, &u, 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v =
          Caster<Device::Type::kMetax>::template Cast<float>(in_raw[e]);
      out_raw[e] = Caster<Device::Type::kMetax>::template Cast<T>(tanhf(v));
    }
    uint4 uo;
    std::memcpy(&uo, out_raw, 16);
    out4[i] = uo;
  }
}

template <typename T>
__global__ void TanhContiguousKernel(T* __restrict__ out,
                                     const T* __restrict__ input,
                                     std::size_t count) {
  const auto start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) {
    const float v =
        Caster<Device::Type::kMetax>::template Cast<float>(input[i]);
    out[i] = Caster<Device::Type::kMetax>::template Cast<T>(tanhf(v));
  }
}

template <typename T>
__global__ void TanhStridedKernel(T* __restrict__ out,
                                  const T* __restrict__ input,
                                  std::size_t count, Layout layout) {
  const auto start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t linear = start; linear < count; linear += step) {
    std::size_t remaining = linear;
    std::int64_t in_off = 0, out_off = 0;
    for (std::int64_t d = layout.ndim; d-- > 0;) {
      const auto coord = static_cast<std::int64_t>(
          remaining % static_cast<std::size_t>(layout.shape[d]));
      remaining /= static_cast<std::size_t>(layout.shape[d]);
      in_off += coord * layout.input_strides[d];
      out_off += coord * layout.out_strides[d];
    }
    const float v =
        Caster<Device::Type::kMetax>::template Cast<float>(input[in_off]);
    out[out_off] = Caster<Device::Type::kMetax>::template Cast<T>(tanhf(v));
  }
}

}  // namespace infini::ops::metax_tanh_detail

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kMetax> : public Tanh {
 public:
  static bool supports(const Tensor input, Tensor out) {
    if (input.shape() != out.shape() || input.dtype() != out.dtype() ||
        input.device() != out.device() || out.HasBroadcastDim() ||
        input.ndim() > 16) {
      return false;
    }
    return input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16;
  }

  Operator(const Tensor input, Tensor out)
      : Tanh{input, out}, count_{out.numel()} {
    if (!supports(input, out)) {
      throw std::invalid_argument(
          "Unsupported MetaX native Tanh configuration");
    }
    layout_.ndim = static_cast<std::int64_t>(out.ndim());
    layout_.contiguous = input.IsContiguous() && out.IsContiguous();
    for (std::size_t d = 0; d < out.ndim(); ++d) {
      layout_.shape[d] = static_cast<std::int64_t>(out.size(d));
      layout_.input_strides[d] = static_cast<std::int64_t>(input.stride(d));
      layout_.out_strides[d] = static_cast<std::int64_t>(out.stride(d));
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (count_ == 0) return;
    auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
        stream_ ? stream_ : nullptr);
    const bool vec8_ok =
        layout_.contiguous &&
        (input_type_ == DataType::kBFloat16 ||
         input_type_ == DataType::kFloat16) &&
        ((count_ & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(input_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Device::Type::kMetax, ListGet<0>(list_tag)>;
          constexpr unsigned kThreads = 256;
          if constexpr (sizeof(T) == 2) {
            if (vec8_ok) {
              const std::size_t vc = count_ / 8;
              const auto blocks = static_cast<unsigned>(
                  std::min<std::size_t>((vc - 1) / kThreads + 1, 65535));
              metax_tanh_detail::TanhContiguousVec8Kernel<T>
                  <<<blocks, kThreads, 0, stream>>>(
                      reinterpret_cast<T*>(out.data()),
                      reinterpret_cast<const T*>(input.data()), vc);
              return;
            }
          }
          const auto blocks = static_cast<unsigned>(
              std::min<std::size_t>((count_ - 1) / kThreads + 1, 65535));
          if (layout_.contiguous) {
            metax_tanh_detail::TanhContiguousKernel<T>
                <<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<T*>(out.data()),
                    reinterpret_cast<const T*>(input.data()), count_);
          } else {
            metax_tanh_detail::TanhStridedKernel<T>
                <<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<T*>(out.data()),
                    reinterpret_cast<const T*>(input.data()), count_, layout_);
          }
        },
        "MetaxTanh::operator()");
  }

 private:
  std::size_t count_{0};
  metax_tanh_detail::Layout layout_{};
};

}  // namespace infini::ops

#endif
