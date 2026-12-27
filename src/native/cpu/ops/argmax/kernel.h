#ifndef INFINI_OPS_CPU_ARGMAX_KERNEL_H_
#define INFINI_OPS_CPU_ARGMAX_KERNEL_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "base/argmax.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "native/cpu/dense_view.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kCpu> : public Argmax,
                                             Caster<Device::Type::kCpu> {
 public:
  static bool supports(const Tensor input, const std::optional<int64_t> dim,
                       const bool keepdim, const Tensor out) {
    return Supports(input, dim, keepdim, out, /*check_storage=*/false, nullptr);
  }

  Operator(const Tensor input, const std::optional<int64_t> dim,
           const bool keepdim, Tensor out)
      : Argmax{input, dim, keepdim, out} {
    std::size_t input_bytes = 0;
    Validate(input, dim, keepdim, out, &input_bytes);
    numel_ = input_bytes / input.element_size();
  }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ ||
        dim != dim_ || keepdim != keepdim_ ||
        out.device().index() != device_index_) {
      throw std::invalid_argument(
          "CPU `Argmax` call metadata changed after `Make`");
    }

    Validate(input, dim, keepdim, out, nullptr);

    DispatchFunc<
        Device::Type::kCpu,
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        input_type_,
        [&](auto dtype_tag) {
          using T = typename decltype(dtype_tag)::type;
          const auto* input_ptr = static_cast<const T*>(input.data());
          auto* out_ptr = static_cast<std::int64_t*>(out.data());
          *out_ptr = ArgmaxIndex(input_ptr, numel_);
        },
        "`Operator<Argmax, Device::Type::kCpu>::operator()`");
  }

 private:
  static bool SupportedInputDtype(DataType dtype) {
    return dtype == DataType::kFloat32 || dtype == DataType::kFloat16 ||
           dtype == DataType::kBFloat16;
  }

  static bool Supports(const Tensor input, const std::optional<int64_t> dim,
                       const bool keepdim, const Tensor out, bool check_storage,
                       std::size_t* input_bytes_out) {
    if (input.device().type() != Device::Type::kCpu ||
        input.device() != out.device() || dim.has_value() || keepdim ||
        !SupportedInputDtype(input.dtype()) ||
        out.dtype() != DataType::kInt64 || out.ndim() != 0) {
      return false;
    }

    std::size_t input_bytes = 0;
    std::size_t out_bytes = 0;
    if (!cpu_dense_view::ContiguousBytes(input, &input_bytes) ||
        input_bytes == 0 || !cpu_dense_view::ContiguousBytes(out, &out_bytes) ||
        out_bytes != sizeof(std::int64_t)) {
      return false;
    }

    if (input_bytes_out != nullptr) {
      *input_bytes_out = input_bytes;
    }

    if (!check_storage) {
      return true;
    }

    if (!cpu_dense_view::ValidAddress(input, input_bytes) ||
        !cpu_dense_view::ValidAddress(out, out_bytes)) {
      return false;
    }

    const auto input_begin = reinterpret_cast<std::uintptr_t>(input.data());
    const auto out_begin = reinterpret_cast<std::uintptr_t>(out.data());
    return !(input_begin < out_begin + out_bytes &&
             out_begin < input_begin + input_bytes);
  }

  static void Validate(const Tensor input, const std::optional<int64_t> dim,
                       const bool keepdim, const Tensor out,
                       std::size_t* input_bytes_out) {
    if (!Supports(input, dim, keepdim, out, /*check_storage=*/true,
                  input_bytes_out)) {
      throw std::invalid_argument(
          "CPU `Argmax` supports only non-empty contiguous `float32`, "
          "`float16`, or `bfloat16` flattened reduction (`dim=None`, "
          "`keepdim=False`) into a disjoint `int64` scalar output");
    }
  }

  template <typename T>
  static std::int64_t ArgmaxIndex(const T* data, std::size_t numel) {
    float best_value = Cast<float>(data[0]);
    std::int64_t best_index = 0;

    if (std::isnan(best_value)) {
      return 0;
    }

    for (std::size_t i = 1; i < numel; ++i) {
      const float value = Cast<float>(data[i]);

      if (std::isnan(value)) {
        return static_cast<std::int64_t>(i);
      }

      if (value > best_value) {
        best_value = value;
        best_index = static_cast<std::int64_t>(i);
      }
    }

    return best_index;
  }

  std::size_t numel_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CPU_ARGMAX_KERNEL_H_
