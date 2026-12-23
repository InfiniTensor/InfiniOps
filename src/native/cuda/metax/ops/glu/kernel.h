#ifndef INFINI_OPS_METAX_GLU_KERNEL_H_
#define INFINI_OPS_METAX_GLU_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "base/glu.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_glu_detail {

template <typename T>
__global__ void GluLastDimVec8Kernel(T* __restrict__ out,
                                     const T* __restrict__ input,
                                     std::size_t d_vec) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  const std::size_t col_vec =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col_vec >= d_vec) return;
  const auto* in4 = reinterpret_cast<const uint4*>(input) + row * (2 * d_vec);
  auto* out4 = reinterpret_cast<uint4*>(out) + row * d_vec;
  T a_raw[8], b_raw[8], o_raw[8];
  const uint4 ua = in4[col_vec];
  const uint4 ub = in4[col_vec + d_vec];
  std::memcpy(a_raw, &ua, 16);
  std::memcpy(b_raw, &ub, 16);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float a =
        Caster<Device::Type::kMetax>::template Cast<float>(a_raw[e]);
    const float b =
        Caster<Device::Type::kMetax>::template Cast<float>(b_raw[e]);
    const float sig = 1.0f / (1.0f + expf(-b));
    o_raw[e] = Caster<Device::Type::kMetax>::template Cast<T>(a * sig);
  }
  uint4 uo;
  std::memcpy(&uo, o_raw, 16);
  out4[col_vec] = uo;
}

template <typename T>
__global__ void GluLastDimKernel(T* __restrict__ out,
                                 const T* __restrict__ input,
                                 std::size_t num_rows, std::size_t d) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  if (row >= num_rows) return;
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= d) return;
  const T* row_in = input + row * (2 * d);
  const float a =
      Caster<Device::Type::kMetax>::template Cast<float>(row_in[col]);
  const float b =
      Caster<Device::Type::kMetax>::template Cast<float>(row_in[col + d]);
  const float sig = 1.0f / (1.0f + expf(-b));
  out[row * d + col] = Caster<Device::Type::kMetax>::template Cast<T>(a * sig);
}

}  // namespace infini::ops::metax_glu_detail

namespace infini::ops {

template <>
class Operator<Glu, Device::Type::kMetax> : public Glu {
 public:
  static bool supports(const Tensor input, const int64_t dim, Tensor out) {
    if (input.ndim() == 0 || input.ndim() != out.ndim() ||
        input.dtype() != out.dtype() || input.device() != out.device() ||
        !input.IsContiguous() || !out.IsContiguous()) {
      return false;
    }
    const int64_t norm_dim =
        dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim;
    if (norm_dim != static_cast<int64_t>(input.ndim()) - 1) return false;
    if (input.size(-1) != 2 * out.size(-1)) return false;
    for (std::size_t i = 0; i + 1 < out.ndim(); ++i) {
      if (input.size(i) != out.size(i)) return false;
    }
    return input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16;
  }

  Operator(const Tensor input, const int64_t dim, Tensor out)
      : Glu{input, dim, out},
        out_numel_{out.numel()},
        hidden_size_{out.size(-1)} {
    if (!supports(input, dim, out)) {
      throw std::invalid_argument("Unsupported MetaX native Glu configuration");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const int64_t,
                  Tensor out) const override {
    if (out_numel_ == 0 || hidden_size_ == 0) return;
    auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
        stream_ ? stream_ : nullptr);
    const std::size_t num_rows = out_numel_ / hidden_size_;
    const bool vec8_ok =
        (input_type_ == DataType::kBFloat16 ||
         input_type_ == DataType::kFloat16) &&
        ((hidden_size_ & 7u) == 0u) && num_rows <= 65535 &&
        ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(input_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Device::Type::kMetax, ListGet<0>(list_tag)>;
          constexpr unsigned kThreads = 256;
          if constexpr (sizeof(T) == 2) {
            if (vec8_ok) {
              const std::size_t d_vec = hidden_size_ / 8;
              dim3 grid(
                  static_cast<unsigned>((d_vec + kThreads - 1) / kThreads),
                  static_cast<unsigned>(num_rows));
              metax_glu_detail::GluLastDimVec8Kernel<T>
                  <<<grid, kThreads, 0, stream>>>(
                      reinterpret_cast<T*>(out.data()),
                      reinterpret_cast<const T*>(input.data()), d_vec);
              return;
            }
          }
          dim3 grid(
              static_cast<unsigned>((hidden_size_ + kThreads - 1) / kThreads),
              static_cast<unsigned>(num_rows));
          metax_glu_detail::GluLastDimKernel<T><<<grid, kThreads, 0, stream>>>(
              reinterpret_cast<T*>(out.data()),
              reinterpret_cast<const T*>(input.data()), num_rows, hidden_size_);
        },
        "MetaxGlu::operator()");
  }

 private:
  std::size_t out_numel_{0};
  std::size_t hidden_size_{0};
};

}  // namespace infini::ops

#endif
