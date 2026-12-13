#ifndef INFINI_OPS_METAX_SUM_KERNEL_H_
#define INFINI_OPS_METAX_SUM_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/sum.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/sum/kernel.h"

namespace infini::ops {

template <>
class Operator<Sum, Device::Type::kMetax, 0>
    : public CudaSum<Runtime<Device::Type::kMetax>> {
 public:
  using CudaSum<Runtime<Device::Type::kMetax>>::CudaSum;

  static bool supports(const Tensor input,
                       const std::optional<std::vector<std::int64_t>> dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       Tensor out) {
    return Supports(input, dim, keepdim, dtype, out, false);
  }

  Operator(const Tensor input,
           const std::optional<std::vector<std::int64_t>> dim,
           const bool keepdim, const std::optional<DataType> dtype, Tensor out)
      : CudaSum<Runtime<Device::Type::kMetax>>(input, dim, keepdim, dtype,
                                               out) {
    Validate(input, dim, keepdim, dtype, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input,
                  const std::optional<std::vector<std::int64_t>> dim,
                  const bool keepdim, const std::optional<DataType> dtype,
                  Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ ||
        dim != dim_ || keepdim != keepdim_ || dtype != dtype_ ||
        out.device().index() != device_index_) {
      throw std::invalid_argument("MetaX Sum metadata changed after Make");
    }
    Validate(input, dim, keepdim, dtype, out);
    CudaSum<Runtime<Device::Type::kMetax>>::operator()(input, dim, keepdim,
                                                       dtype, out);
  }

 private:
  static bool Supports(const Tensor input,
                       const std::optional<std::vector<std::int64_t>> dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       Tensor out, bool invocation) {
    if (input.device().type() != Device::Type::kMetax ||
        input.device() != out.device() || input.dtype() != out.dtype() ||
        !dim || dim->size() != 1 || keepdim ||
        (dtype && *dtype != input.dtype()) || input.shape().size() < 1 ||
        input.shape().size() > 4 ||
        out.shape().size() + 1 != input.shape().size())
      return false;
    if (input.dtype() != DataType::kFloat16 &&
        input.dtype() != DataType::kBFloat16 &&
        input.dtype() != DataType::kFloat32)
      return false;
    const auto rank = input.shape().size();
    if ((*dim)[0] < 0 || static_cast<std::size_t>((*dim)[0]) >= rank)
      return false;
    const auto axis = static_cast<std::size_t>((*dim)[0]);
    if (input.shape()[axis] == 0 || input.strides().size() != rank ||
        out.strides().size() != out.shape().size())
      return false;
    std::size_t output_count = 1;
    std::size_t output_dimension = 0;
    for (std::size_t d = 0; d < rank; ++d) {
      const auto extent = input.shape()[d];
      const auto stride = input.strides()[d];
      if (!extent || stride < 0 ||
          extent > static_cast<std::size_t>(
                       std::numeric_limits<std::int64_t>::max()) ||
          static_cast<std::uint64_t>(stride) >
              static_cast<std::uint64_t>(
                  std::numeric_limits<std::int64_t>::max()))
        return false;
      if (d != axis) {
        if (out.shape()[output_dimension++] != extent ||
            output_count > std::numeric_limits<std::size_t>::max() / extent)
          return false;
        output_count *= extent;
      }
    }
    if (!CheckedContiguous(out)) return false;
    if (!invocation) return true;
    int current_device = -1;
    if (mcGetDevice(&current_device) != mcSuccess ||
        current_device != input.device().index() || !input.data() ||
        !out.data() ||
        reinterpret_cast<std::uintptr_t>(input.data()) % input.element_size() ||
        reinterpret_cast<std::uintptr_t>(out.data()) % out.element_size())
      return false;
    return true;
  }

  static bool CheckedContiguous(const Tensor tensor) {
    std::size_t expected = 1;
    for (std::size_t i = tensor.shape().size(); i > 0; --i) {
      if (tensor.shape()[i - 1] == 1) continue;
      if (expected > static_cast<std::size_t>(
                         std::numeric_limits<Tensor::Stride>::max()) ||
          tensor.strides()[i - 1] != static_cast<Tensor::Stride>(expected))
        return false;
      if (tensor.shape()[i - 1] &&
          expected >
              std::numeric_limits<std::size_t>::max() / tensor.shape()[i - 1])
        return false;
      expected *= tensor.shape()[i - 1];
    }
    return true;
  }

  static void Validate(const Tensor input,
                       const std::optional<std::vector<std::int64_t>> dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       Tensor out) {
    if (!Supports(input, dim, keepdim, dtype, out, true)) {
      throw std::invalid_argument(
          "unsupported MetaX Sum metadata, device or alias");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_SUM_KERNEL_H_
