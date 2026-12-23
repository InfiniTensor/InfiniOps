// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infini::ops::nvidia_sum {

struct Layout {
  // Bounded by-value descriptor, matching the other strided device reductions.
  static constexpr std::size_t capacity = 8;
  std::int64_t shape[capacity]{};
  std::int64_t stride[capacity]{};
  std::int32_t rank{};
  std::int32_t axis{};
  std::int64_t reduce_length{};
};
INFINIOPS_INTERNAL void Launch(const void* input, void* out, DataType dtype, Layout layout,
            std::size_t output_count, cudaStream_t stream);

class Submission {
public:
  static bool supports(const Tensor &input,
                       const std::optional<std::vector<std::int64_t>> &dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       const Tensor &out, bool invocation, bool extended = false) {
    if (!extended && (keepdim || input.shape().size() > 4))
      return false;
    if (input.device().type() != Device::Type::kNvidia ||
        input.device() != out.device() || input.dtype() != out.dtype() ||
        !dim || dim->size() != 1 ||
        (dtype && *dtype != input.dtype()) || input.shape().size() < 1 ||
        input.shape().size() > Layout::capacity ||
        out.shape().size() != input.shape().size() - (keepdim ? 0 : 1))
      return false;
    if (input.dtype() != DataType::kFloat16 &&
        input.dtype() != DataType::kBFloat16 &&
        input.dtype() != DataType::kFloat32)
      return false;
    if (input.dtype() == DataType::kBFloat16) {
      int major = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                 input.device().index()) != cudaSuccess || major < 8)
        return false;
    }
    const auto rank = input.shape().size();
    if ((*dim)[0] < 0 || static_cast<std::size_t>((*dim)[0]) >= rank)
      return false;
    const auto axis = static_cast<std::size_t>((*dim)[0]);
    if (input.shape()[axis] == 0 || input.strides().size() != rank ||
        out.strides().size() != out.shape().size())
      return false;
    std::size_t output_count = 1;
    std::size_t output_dimension = 0;
    std::size_t last_element = 0;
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
      if (extent - 1 >
          (std::numeric_limits<std::size_t>::max() - last_element) /
              static_cast<std::size_t>(stride ? stride : 1))
        return false;
      last_element += (extent - 1) * static_cast<std::size_t>(stride);
      // A retained length-one axis does not change the linear output order.
      if (d == axis) {
        if (keepdim && out.shape()[output_dimension++] != 1)
          return false;
      } else {
        if (out.shape()[output_dimension++] != extent ||
            output_count > std::numeric_limits<std::size_t>::max() / extent)
          return false;
        output_count *= extent;
      }
    }
    const auto width = input.element_size();
    if (!width ||
        last_element > static_cast<std::size_t>(
                           std::numeric_limits<std::int64_t>::max()) ||
        last_element == std::numeric_limits<std::size_t>::max() ||
        last_element + 1 > std::numeric_limits<std::size_t>::max() / width ||
        output_count > std::numeric_limits<std::int64_t>::max() ||
        output_count > std::numeric_limits<std::size_t>::max() / width ||
        !CheckedContiguous(out))
      return false;
    if (!invocation) return true;
    int current_device = -1;
    if (cudaGetDevice(&current_device) != cudaSuccess ||
        current_device != input.device().index() || !input.data() ||
        !out.data() || reinterpret_cast<std::uintptr_t>(input.data()) % width ||
        reinterpret_cast<std::uintptr_t>(out.data()) % width)
      return false;
    return !Overlaps(input.data(), (last_element + 1) * width, out.data(),
                     output_count * width);
  }

  Submission(const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
             bool keepdim, std::optional<DataType> dtype, const Tensor &out, bool extended = false) {
    validate(input, dim, keepdim, dtype, out, extended);
    layout_.rank = static_cast<std::int32_t>(input.shape().size());
    layout_.axis = static_cast<std::int32_t>((*dim)[0]);
    layout_.reduce_length =
        static_cast<std::int64_t>(input.shape()[layout_.axis]);
    for (std::int32_t d = 0; d < layout_.rank; ++d) {
      layout_.shape[d] = static_cast<std::int64_t>(input.shape()[d]);
      layout_.stride[d] = static_cast<std::int64_t>(input.strides()[d]);
    }
  }

  void run(cudaStream_t stream, const Tensor &input, const Tensor &out) const {
    Launch(input.data(), const_cast<void *>(out.data()), input.dtype(), layout_,
           out.numel(), stream);
  }

  static void validate(const Tensor &input,
                       const std::optional<std::vector<std::int64_t>> &dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       const Tensor &out, bool extended = false) {
    if (!supports(input, dim, keepdim, dtype, out, true, extended)) {
      throw std::invalid_argument(
          "unsupported NVIDIA Sum metadata, device or alias");
    }
  }

private:
  Layout layout_{};
  static bool CheckedContiguous(const Tensor &tensor) {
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
  static bool Overlaps(const void* a, std::size_t a_bytes, const void* b,
                       std::size_t b_bytes) {
    const auto first = reinterpret_cast<std::uintptr_t>(a);
    const auto second = reinterpret_cast<std::uintptr_t>(b);
    const auto max = std::numeric_limits<std::uintptr_t>::max();
    return a_bytes > max - first || b_bytes > max - second ||
           (first < second + b_bytes && second < first + a_bytes);
  }
};

} // namespace infini::ops::nvidia_sum
