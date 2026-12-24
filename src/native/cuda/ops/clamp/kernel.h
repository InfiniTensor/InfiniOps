#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_H_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "base/clamp.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/ops/clamp/kernel.cuh"

namespace infini::ops {

namespace cuda_clamp_detail {

using FloatTypes =
    List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;

}  // namespace cuda_clamp_detail

template <typename Backend>
class CudaClamp : public Clamp {
 public:
  using Clamp::Clamp;

  static bool supports(const Tensor input, const std::optional<double>,
                       const std::optional<double>, const Tensor out) {
    return ValidIO(input, out);
  }

  static bool supports(const Tensor input, const std::optional<Tensor> lower,
                       const std::optional<Tensor> upper, const Tensor out) {
    return ValidIO(input, out) && ValidBound(lower, out) &&
           ValidBound(upper, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::optional<double> lower,
                  const std::optional<double> upper,
                  Tensor out) const override {
    if (!supports(input, lower, upper, out)) {
      throw std::invalid_argument("Unsupported CUDA Clamp operands");
    }
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    Launch(input, out, nullptr, nullptr, lower.value_or(-infinity),
           upper.value_or(infinity));
  }

  void operator()(const Tensor input, const std::optional<Tensor> lower,
                  const std::optional<Tensor> upper,
                  Tensor out) const override {
    if (!supports(input, lower, upper, out)) {
      throw std::invalid_argument(
          "CUDA Clamp requires same-device scalar bounds");
    }
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    Launch(input, out, lower ? lower->data() : nullptr,
           upper ? upper->data() : nullptr, -infinity, infinity);
  }

 private:
  static bool ValidIO(const Tensor input, const Tensor out) {
    if (input.device().type() != Backend::kDeviceType ||
        input.device() != out.device() || input.shape() != out.shape() ||
        input.dtype() != out.dtype() ||
        !detail::ListContains(out.dtype(), cuda_clamp_detail::FloatTypes{}) ||
        !input.IsContiguous() || !out.IsContiguous()) {
      return false;
    }
    if (!out.numel()) return true;
    const auto src = reinterpret_cast<std::uintptr_t>(input.data());
    const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
    return src && dst &&
           (src == dst || std::max(src, dst) - std::min(src, dst) >=
                              out.numel() * out.element_size());
  }

  static bool ValidBound(const std::optional<Tensor> bound, const Tensor out) {
    if (!bound) return true;
    if (bound->device() != out.device() || bound->dtype() != out.dtype() ||
        bound->numel() != 1 || !bound->data())
      return false;
    const auto storage = reinterpret_cast<std::uintptr_t>(out.data());
    const auto bound_ptr = reinterpret_cast<std::uintptr_t>(bound->data());
    return bound_ptr < storage ||
           bound_ptr - storage >= out.numel() * out.element_size();
  }

  void Launch(const Tensor input, Tensor out, const void* lower_tensor,
              const void* upper_tensor, double lower, double upper) const {
    const auto count = out.numel();
    if (!count) return;
    constexpr unsigned threads = 256;
    const auto blocks = std::min<std::size_t>((count - 1) / threads + 1, 65535);
    const auto stream = static_cast<typename Backend::Stream>(stream_);
    DispatchFunc<cuda_clamp_detail::FloatTypes>(
        {static_cast<int64_t>(out.dtype())},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          using Convert = Caster<Backend::kDeviceType>;
          const float lo =
              Convert::template Cast<float>(Convert::template Cast<T>(lower));
          const float hi =
              Convert::template Cast<float>(Convert::template Cast<T>(upper));
          cuda_clamp_detail::ClampValues<Backend::kDeviceType, T>
              <<<blocks, threads, 0, stream>>>(
                  static_cast<const T*>(input.data()),
                  static_cast<T*>(out.data()), count,
                  static_cast<const T*>(lower_tensor),
                  static_cast<const T*>(upper_tensor), lo, hi);
        },
        "CUDA Clamp");
  }
};

}  // namespace infini::ops

#endif
