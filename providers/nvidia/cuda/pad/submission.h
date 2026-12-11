#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "../../../common/cuda_style/view_storage.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infini::ops::nvidia_pad_detail {

// Layout ABI and support checks derived from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
struct Layout {
  std::int64_t ndim = 0;
  std::int64_t input_shape[16]{};
  std::int64_t output_shape[16]{};
  std::int64_t input_strides[16]{};
  std::int64_t output_strides[16]{};
  std::int64_t left_padding[16]{};
};

void Launch(const void *input, void *out, DataType dtype, double value,
            Layout layout, std::size_t output_count, cudaStream_t stream);

using cuda_style::nonoverlapping_output;
using cuda_style::overlaps;
using cuda_style::span_bytes;

class Submission {
public:
  static bool supports(const Tensor &input, const std::vector<std::int64_t> &padding,
                       const Tensor &out) {
    const auto ndim = input.ndim();
    if (input.device().type() != Device::Type::kNvidia ||
        input.device() != out.device() || input.dtype() != out.dtype() ||
        (input.dtype() != DataType::kFloat16 && input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32 && input.dtype() != DataType::kFloat64) ||
        ndim == 0 || ndim > 16 || out.ndim() != ndim ||
        input.strides().size() != ndim || out.strides().size() != ndim ||
        padding.empty() || padding.size() % 2 || padding.size() > 2 * ndim ||
        !nonoverlapping_output(out))
      return false;
    if (!owns_device(input.device()))
      return false;
    constexpr auto max_i64 = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    std::size_t input_count = 1, output_count = 1;
    bool any_padding = false;
    for (std::size_t axis = 0; axis < ndim; ++axis) {
      const auto in_size = input.size(axis);
      const auto out_size = out.size(axis);
      const auto in_stride = input.stride(axis);
      const auto out_stride = out.stride(axis);
      const auto pair = ndim - 1 - axis;
      const auto left = pair < padding.size() / 2 ? padding[2 * pair] : 0;
      const auto right = pair < padding.size() / 2 ? padding[2 * pair + 1] : 0;
      if (left < 0 || right < 0 || in_size > max_i64 || out_size > max_i64 ||
          in_stride < 0 || out_stride < 0 ||
          static_cast<std::uint64_t>(in_stride) > max_i64 ||
          static_cast<std::uint64_t>(out_stride) > max_i64 ||
          static_cast<std::uint64_t>(left) > max_i64 - in_size ||
          static_cast<std::uint64_t>(right) > max_i64 - in_size - static_cast<std::uint64_t>(left) ||
          out_size != in_size + static_cast<std::size_t>(left) + static_cast<std::size_t>(right) ||
          (in_size && input_count > std::numeric_limits<std::size_t>::max() / in_size) ||
          (out_size && output_count > std::numeric_limits<std::size_t>::max() / out_size))
        return false;
      input_count *= in_size;
      output_count *= out_size;
      any_padding |= left != 0 || right != 0;
    }
    std::size_t input_bytes = 0, output_bytes = 0;
    if (!span_bytes(input, input_bytes) || !span_bytes(out, output_bytes))
      return false;
    const bool exact_inplace = !any_padding && input.data() == out.data() &&
                               input.shape() == out.shape() && input.strides() == out.strides();
    return !overlaps(input, input_bytes, out, output_bytes) || exact_inplace;
  }

  Submission(const Tensor &input, const std::vector<std::int64_t> &padding,
             double value, const Tensor &out)
      : device_(input.device()), dtype_(input.dtype()), value_(value),
        exact_inplace_layout_(input.shape() == out.shape() && input.strides() == out.strides()) {
    if (!supports(input, padding, out))
      throw std::invalid_argument("unsupported NVIDIA Pad metadata, mode, device or alias");
    layout_.ndim = static_cast<std::int64_t>(input.ndim());
    for (std::size_t axis = 0; axis < input.ndim(); ++axis) {
      const auto pair = input.ndim() - 1 - axis;
      layout_.input_shape[axis] = static_cast<std::int64_t>(input.size(axis));
      layout_.output_shape[axis] = static_cast<std::int64_t>(out.size(axis));
      layout_.input_strides[axis] = static_cast<std::int64_t>(input.stride(axis));
      layout_.output_strides[axis] = static_cast<std::int64_t>(out.stride(axis));
      layout_.left_padding[axis] = pair < padding.size() / 2 ? padding[2 * pair] : 0;
    }
    span_bytes(input, input_bytes_);
    span_bytes(out, out_bytes_);
  }

  void run(cudaStream_t stream, const Tensor &input, const Tensor &out) const {
    const bool inplace = input.data() == out.data() && exact_inplace_layout_;
    if (!owns_device(device_) || (input_bytes_ && !input.data()) ||
        (out_bytes_ && !out.data()) ||
        (overlaps(input, input_bytes_, out, out_bytes_) && !inplace))
      throw std::invalid_argument("NVIDIA Pad current device, pointer or alias changed after Make");
    if (!out.numel() || inplace)
      return;
    Launch(input.data(), const_cast<void *>(out.data()), dtype_, value_, layout_, out.numel(), stream);
  }

private:
  static bool owns_device(Device device) {
    int current = -1;
    return cudaGetDevice(&current) == cudaSuccess && current == device.index();
  }

  Device device_;
  DataType dtype_;
  double value_;
  Layout layout_{};
  std::size_t input_bytes_ = 0, out_bytes_ = 0;
  bool exact_inplace_layout_;
};

} // namespace infini::ops::nvidia_pad_detail
