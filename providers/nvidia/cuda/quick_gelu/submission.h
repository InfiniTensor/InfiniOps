// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/detail/device_properties.h>
#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "native/cuda/nvidia/ops/binary_view_capture.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infini::ops::nvidia_quick_gelu {

struct Layout {
  std::size_t shape[8];
  std::size_t input_strides[8];
  std::size_t out_strides[8];
  unsigned rank;
};
INFINIOPS_INTERNAL void Launch(const void* input, void* out, DataType dtype, Layout layout,
            std::size_t count, cudaStream_t stream);

class Submission {
public:
  static bool supports(const Tensor &input, const Tensor &out) {
    using namespace nvidia_binary_view;
    const auto rank = input.shape().size();
    if (input.device().type() != Device::Type::kNvidia ||
        input.device() != out.device() || rank > 8 ||
        input.strides().size() != rank || out.strides().size() != rank ||
        input.shape() != out.shape() || input.dtype() != out.dtype() ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32) ||
        !NonOverlappingOutput(out))
      return false;
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      if (input.strides()[axis] < 0 || out.strides()[axis] < 0 ||
          (input.shape()[axis] &&
           count >
               std::numeric_limits<std::size_t>::max() / input.shape()[axis]))
        return false;
      count *= input.shape()[axis];
    }
    std::size_t input_bytes = 0, out_bytes = 0;
    if (!SpanBytes(input, &input_bytes) || !SpanBytes(out, &out_bytes) ||
        input_bytes > static_cast<std::size_t>(
                          std::numeric_limits<std::ptrdiff_t>::max()) ||
        out_bytes > static_cast<std::size_t>(
                        std::numeric_limits<std::ptrdiff_t>::max()))
      return false;
    const auto width = input.element_size();
    if ((input_bytes &&
         reinterpret_cast<std::uintptr_t>(input.data()) % width) ||
        (out_bytes && reinterpret_cast<std::uintptr_t>(out.data()) % width))
      return false;
    const bool exact_inplace = input.data() == out.data() &&
                               input.strides() == out.strides() &&
                               NonOverlappingOutput(input);
    if (Overlaps(input, input_bytes, out, out_bytes) && !exact_inplace)
      return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess ||
        current != input.device().index())
      return false;
    if (input.dtype() != DataType::kFloat32) {
      device_properties::Architecture<cudaDeviceProp> prop{};
      if (!device_properties::read(prop, current, cudaGetDeviceProperties, cudaSuccess)) return false;
      const int sm = 10 * prop.major + prop.minor;
      if (sm < (input.dtype() == DataType::kBFloat16 ? 80 : 53)) return false;
    }
    return true;
  }

  Submission(const Tensor &input, const Tensor &out)
      : device_(input.device()), dtype_(input.dtype()) {
    if (!supports(input, out))
      throw std::invalid_argument("unsupported NVIDIA QuickGelu metadata, device or alias");
    count_ = input.numel();
    nvidia_binary_view::SpanBytes(input, &input_bytes_);
    nvidia_binary_view::SpanBytes(out, &out_bytes_);
    exact_inplace_layout_ = input.strides() == out.strides();
    layout_.rank = static_cast<unsigned>(input.ndim());
    for (std::size_t axis = 0; axis < input.ndim(); ++axis) {
      layout_.shape[axis] = input.shape()[axis];
      layout_.input_strides[axis] =
          static_cast<std::size_t>(input.strides()[axis]);
      layout_.out_strides[axis] = static_cast<std::size_t>(out.strides()[axis]);
    }
  }
  void run(cudaStream_t stream, const Tensor &input, const Tensor &out) const {
    int current = -1;
    const auto bound = [](const Tensor &tensor, std::size_t bytes) {
      return !bytes ||
             (tensor.data() && reinterpret_cast<std::uintptr_t>(tensor.data()) %
                                       tensor.element_size() ==
                                   0);
    };
    if (cudaGetDevice(&current) != cudaSuccess || current != device_.index() ||
        !bound(input, input_bytes_) || !bound(out, out_bytes_) ||
        (nvidia_binary_view::Overlaps(input, input_bytes_, out, out_bytes_) &&
         !(input.data() == out.data() && exact_inplace_layout_)))
      throw std::invalid_argument(
          "NVIDIA QuickGelu current device, pointer or alias changed after "
          "Make");
    if (!count_) return;
    Launch(input.data(), const_cast<void *>(out.data()), dtype_, layout_, count_, stream);
  }

private:
  Device device_;
  DataType dtype_;
  std::size_t count_ = 0;
  Layout layout_{};
  std::size_t input_bytes_ = 0, out_bytes_ = 0;
  bool exact_inplace_layout_ = false;
};

} // namespace infini::ops::nvidia_quick_gelu
