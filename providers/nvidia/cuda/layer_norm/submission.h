// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/detail/device_properties.h>
#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "native/cuda/nvidia/ops/binary_view_capture.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace infini::ops::nvidia_layer_norm {

struct Layout {
  std::size_t shape[8];
  std::size_t input_strides[8];
  std::size_t out_strides[8];
  std::size_t weight_stride;
  std::size_t bias_stride;
  std::size_t dim;
  unsigned rank;
};

INFINIOPS_INTERNAL void Launch(const void* input, const void* weight, const void* bias, void* out,
            DataType dtype, Layout layout, std::size_t rows, float eps,
            cudaStream_t stream);

// Preparation owns the launch layout and storage spans. Live tensor addresses
// and the execution stream are supplied on each submission.
class Submission {
public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> &bias, Tensor out) {
    using namespace nvidia_binary_view;
    const auto rank = input.shape().size();
    if (input.device().type() != Device::Type::kNvidia ||
        input.device() != weight.device() || input.device() != out.device() ||
        (bias && input.device() != bias->device()) || rank < 1 || rank > 8 ||
        rank != input.strides().size() || out.shape() != input.shape() ||
        out.strides().size() != rank || weight.shape().size() != 1 ||
        weight.strides().size() != 1 ||
        (bias && (bias->shape().size() != 1 || bias->strides().size() != 1)) ||
        input.shape()[rank - 1] == 0 ||
        weight.shape()[0] != input.shape()[rank - 1] ||
        (bias && bias->shape()[0] != input.shape()[rank - 1]) ||
        input.dtype() != weight.dtype() || input.dtype() != out.dtype() ||
        (bias && bias->dtype() != input.dtype()) ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32) ||
        !NonOverlappingOutput(out))
      return false;

    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess ||
        current != input.device().index())
      return false;
    if (input.dtype() == DataType::kBFloat16) {
      device_properties::Architecture<cudaDeviceProp> prop{};
      if (!device_properties::read(prop, current, cudaGetDeviceProperties, cudaSuccess) ||
          prop.major < 8)
        return false;
    }
    std::size_t rows = 1;
    for (std::size_t i = 0; i + 1 < rank; ++i) {
      if (input.shape()[i] &&
          rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                     input.shape()[i])
        return false;
      rows *= input.shape()[i];
    }
    if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        input.shape()[rank - 1] >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        weight.strides()[0] < 0 || (bias && bias->strides()[0] < 0))
      return false;
    std::size_t input_bytes, weight_bytes, out_bytes, bias_bytes = 0;
    if (!SpanBytes(input, &input_bytes) || !SpanBytes(weight, &weight_bytes) ||
        !SpanBytes(out, &out_bytes) || (bias && !SpanBytes(*bias, &bias_bytes)))
      return false;
    const auto width = input.element_size();
    if ((input_bytes &&
         reinterpret_cast<std::uintptr_t>(input.data()) % width) ||
        (weight_bytes &&
         reinterpret_cast<std::uintptr_t>(weight.data()) % width) ||
        (out_bytes && reinterpret_cast<std::uintptr_t>(out.data()) % width) ||
        (bias_bytes && reinterpret_cast<std::uintptr_t>(bias->data()) % width))
      return false;
    const bool exact_inplace = input.data() == out.data() &&
                               input.strides() == out.strides() &&
                               NonOverlappingOutput(input);
    return !Overlaps(out, out_bytes, weight, weight_bytes) &&
           (!bias || !Overlaps(out, out_bytes, *bias, bias_bytes)) &&
           (!Overlaps(out, out_bytes, input, input_bytes) || exact_inplace);
  }

  Submission(const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
             float eps, const Tensor &out)
      : device_(input.device()), dtype_(input.dtype()), eps_(eps) {
    if (!supports(input, weight, bias, out))
      throw std::invalid_argument("unsupported NVIDIA LayerNorm metadata, device or alias");
    using namespace nvidia_binary_view;
    SpanBytes(input, &input_bytes_);
    SpanBytes(weight, &weight_bytes_);
    SpanBytes(out, &out_bytes_);
    if (bias) SpanBytes(*bias, &bias_bytes_);
    // An identical input layout inherits the validated output non-overlap.
    exact_inplace_layout_ = input.strides() == out.strides();
    layout_.rank = static_cast<unsigned>(input.ndim());
    layout_.dim = input.size(-1);
    layout_.weight_stride = static_cast<std::size_t>(weight.stride(0));
    layout_.bias_stride = bias ? static_cast<std::size_t>(bias->stride(0)) : 0;
    for (std::size_t i = 0; i < input.ndim(); ++i) {
      layout_.shape[i] = input.shape()[i];
      layout_.input_strides[i] = static_cast<std::size_t>(input.strides()[i]);
      layout_.out_strides[i] = static_cast<std::size_t>(out.strides()[i]);
      if (i + 1 < input.ndim()) rows_ *= input.shape()[i];
    }
  }

  void run(cudaStream_t stream, const Tensor &input, const Tensor &weight,
           const std::optional<Tensor> &bias, const Tensor &out) const {
    using namespace nvidia_binary_view;
    const auto bound = [](const Tensor tensor, std::size_t bytes) {
      return !bytes ||
             (tensor.data() && reinterpret_cast<std::uintptr_t>(tensor.data()) %
                                       tensor.element_size() ==
                                   0);
    };
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device_.index() ||
        !bound(input, input_bytes_) || !bound(weight, weight_bytes_) ||
        !bound(out, out_bytes_) || (bias && !bound(*bias, bias_bytes_)) ||
        Overlaps(out, out_bytes_, weight, weight_bytes_) ||
        (bias && Overlaps(out, out_bytes_, *bias, bias_bytes_)) ||
        (Overlaps(out, out_bytes_, input, input_bytes_) &&
         !(input.data() == out.data() && exact_inplace_layout_)))
      throw std::invalid_argument(
          "NVIDIA LayerNorm current device, pointer or alias changed after "
          "Make");
    if (!rows_) return;
    Launch(
        input.data(), weight.data(), bias ? bias->data() : nullptr, const_cast<void *>(out.data()),
        dtype_, layout_, rows_, eps_, stream);
  }

private:
  Layout layout_{};
  std::size_t rows_ = 1;
  std::size_t input_bytes_ = 0, weight_bytes_ = 0, out_bytes_ = 0, bias_bytes_ = 0;
  bool exact_inplace_layout_ = false;
  Device device_;
  DataType dtype_;
  float eps_;
};

} // namespace infini::ops::nvidia_layer_norm
