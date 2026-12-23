#ifndef INFINI_OPS_METAX_ADD_KERNEL_H_
#define INFINI_OPS_METAX_ADD_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/add/kernel.h"

namespace infini::ops::metax_add_detail {

template <typename T>
__global__ void AddContiguousVec8Kernel(T* __restrict__ out,
                                        const T* __restrict__ a,
                                        const T* __restrict__ b, float alpha,
                                        std::size_t vec_count) {
  const auto start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const auto* a4 = reinterpret_cast<const uint4*>(a);
  const auto* b4 = reinterpret_cast<const uint4*>(b);
  auto* o4 = reinterpret_cast<uint4*>(out);
  for (std::size_t i = start; i < vec_count; i += step) {
    T ra[8], rb[8], ro[8];
    const uint4 ua = a4[i];
    const uint4 ub = b4[i];
    std::memcpy(ra, &ua, 16);
    std::memcpy(rb, &ub, 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float fa =
          Caster<Device::Type::kMetax>::template Cast<float>(ra[e]);
      const float fb =
          Caster<Device::Type::kMetax>::template Cast<float>(rb[e]);
      ro[e] =
          Caster<Device::Type::kMetax>::template Cast<T>(fmaf(alpha, fb, fa));
    }
    uint4 uo;
    std::memcpy(&uo, ro, 16);
    o4[i] = uo;
  }
}

}  // namespace infini::ops::metax_add_detail

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kMetax>
    : public CudaAdd<Runtime<Device::Type::kMetax>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaAdd<Runtime<Device::Type::kMetax>>::CudaAdd;

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (is_input_contiguous_ && is_other_contiguous_ && is_out_contiguous_ &&
        (input_type_ == DataType::kBFloat16 ||
         input_type_ == DataType::kFloat16) &&
        output_size_ > 0 && ((output_size_ & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(other.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u)) {
      auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
          stream_ ? stream_ : nullptr);
      const std::size_t vc = output_size_ / 8;
      constexpr unsigned kThreads = 256;
      const auto blocks = static_cast<unsigned>(
          std::min<std::size_t>((vc - 1) / kThreads + 1, 65535));
      const float alpha_f = static_cast<float>(alpha);
      DispatchFunc<ReducedFloatTypes>(
          {static_cast<int64_t>(input_type_)},
          [&](auto list_tag) {
            using T = TypeMapType<Device::Type::kMetax, ListGet<0>(list_tag)>;
            metax_add_detail::AddContiguousVec8Kernel<T>
                <<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<T*>(out.data()),
                    reinterpret_cast<const T*>(input.data()),
                    reinterpret_cast<const T*>(other.data()), alpha_f, vc);
          },
          "MetaxAddVec8");
      return;
    }
    CudaAdd<Runtime<Device::Type::kMetax>>::operator()(input, other, alpha,
                                                       out);
  }
};

}  // namespace infini::ops

#endif
