#pragma once

#include "../common/runtime.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>

namespace infini::ops::cambricon {
// Descriptor layout and submission follow the fixed Cambricon Softmax in
// InfiniOps 1ca4777. The old entry point retains its assertion policy.
template <bool Strict> class SoftmaxSubmission {
public:
  SoftmaxSubmission(const Tensor &input, std::size_t axis, const Tensor &out)
      : empty_(out.numel() == 0) {
    if (empty_)
      return;

    const auto prefix = std::accumulate(input.shape().begin(),
        input.shape().begin() + axis, std::size_t{1}, std::multiplies<>{});
    const auto suffix = std::accumulate(input.shape().begin() + axis + 1,
        input.shape().end(), std::size_t{1}, std::multiplies<>{});
    const std::array<std::int64_t, 3> shape{
        static_cast<std::int64_t>(prefix), static_cast<std::int64_t>(input.size(axis)),
        static_cast<std::int64_t>(suffix)};
    handle_ = cnnl::create_handle<Strict>();
    input_ = descriptor(input.dtype(), shape, descriptor_strides(input, axis));
    out_ = descriptor(out.dtype(), shape, descriptor_strides(out, axis));

    if (!input.IsContiguous() || !out.IsContiguous()) {
      dense_ = descriptor(input.dtype(), shape, {shape[1] * shape[2], shape[2], 1});
      std::size_t in_bytes = 0, out_bytes = 0;
      cnnl::check<Strict>(cnnlGetCopyWorkspaceSize(handle_.get(), input_.get(), dense_.get(), &in_bytes) ==
                CNNL_STATUS_SUCCESS, "cnnlGetCopyWorkspaceSize input");
      cnnl::check<Strict>(cnnlGetCopyWorkspaceSize(handle_.get(), dense_.get(), out_.get(), &out_bytes) ==
                CNNL_STATUS_SUCCESS, "cnnlGetCopyWorkspaceSize output");
      copy_bytes_ = std::max(in_bytes, out_bytes);
      tensor_bytes_ = (out.numel() * out.element_size() + 127) / 128 * 128;
      if constexpr (!Strict)
        default_workspace_ = cnnl::allocate<false>(workspace_size_in_bytes());
    }
  }

  std::size_t workspace_size_in_bytes() const { return 2 * tensor_bytes_ + copy_bytes_; }

  void execute(void *queue, void *workspace, std::size_t supplied_bytes,
               const Tensor &input, const Tensor &out) const {
    if (empty_)
      return;
    cnnl::check<Strict>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(queue)) == CNNL_STATUS_SUCCESS,
          "cnnlSetQueue");
    auto *output = const_cast<void *>(out.data());
    if (!dense_) {
      softmax(input_.get(), input.data(), out_.get(), output);
      return;
    }

    if constexpr (!Strict) {
      if (!workspace) {
        workspace = default_workspace_.get();
        supplied_bytes = workspace_size_in_bytes();
      }
    }
    cnnl::check<Strict>(!workspace_size_in_bytes() ||
                            (workspace && supplied_bytes >= workspace_size_in_bytes()),
                        "Cambricon Softmax requires a sufficiently large workspace");
    auto *buffer = static_cast<char *>(workspace);
    auto *dense_out = buffer + tensor_bytes_;
    auto *copy_workspace = buffer + 2 * tensor_bytes_;
    copy(input_.get(), input.data(), dense_.get(), buffer, copy_workspace);
    softmax(dense_.get(), buffer, dense_.get(), dense_out);
    copy(dense_.get(), dense_out, out_.get(), output, copy_workspace);
  }

private:
  static std::array<std::int64_t, 3> descriptor_strides(const Tensor &tensor, std::size_t axis) {
    return {axis == 0 ? tensor.stride(0) * static_cast<Tensor::Stride>(tensor.size(0))
                      : tensor.stride(axis - 1),
            tensor.stride(axis), axis + 1 == tensor.ndim() ? 1 : tensor.strides().back()};
  }

  static cnnl::Descriptor descriptor(DataType dtype, const std::array<std::int64_t, 3> &shape,
                                     const std::array<std::int64_t, 3> &strides) {
    return cnnl::create_descriptor<Strict>(dtype, 3, shape.data(), strides.data());
  }

  void softmax(cnnlTensorDescriptor_t input_desc, const void *input,
               cnnlTensorDescriptor_t output_desc, void *out) const {
    cnnl::check<Strict>(cnnlSoftmaxForward(handle_.get(), CNNL_SOFTMAX_ACCURATE,
                            CNNL_SOFTMAX_MODE_MEDIUM_DIMENSION, nullptr, input_desc,
                            input, nullptr, output_desc, out) == CNNL_STATUS_SUCCESS,
          "cnnlSoftmaxForward");
  }

  void copy(cnnlTensorDescriptor_t input_desc, const void *input,
            cnnlTensorDescriptor_t output_desc, void *out, void *workspace) const {
    cnnl::check<Strict>(cnnlCopy_v2(handle_.get(), input_desc, input, output_desc, out,
                      workspace, copy_bytes_) == CNNL_STATUS_SUCCESS, "cnnlCopy_v2");
  }

  cnnl::Handle handle_;
  cnnl::Descriptor input_, out_, dense_;
  cnnl::DeviceBuffer default_workspace_;
  std::size_t tensor_bytes_ = 0, copy_bytes_ = 0;
  bool empty_;
};

inline bool collapsible(const Tensor &tensor, std::size_t begin, std::size_t end) {
  constexpr auto max_stride = std::numeric_limits<Tensor::Stride>::max();
  for (auto axis = begin + 1; axis < end; ++axis) {
    const auto stride = tensor.stride(axis);
    const auto extent = tensor.size(axis);
    if (stride < 0 || static_cast<std::size_t>(stride) > max_stride / extent ||
        tensor.stride(axis - 1) != stride * static_cast<Tensor::Stride>(extent))
      return false;
  }
  return true;
}

inline bool softmax_layout(const Tensor &tensor, std::size_t axis) {
  constexpr auto max_stride = std::numeric_limits<Tensor::Stride>::max();
  return !(axis == 0 && static_cast<std::size_t>(tensor.stride(0)) >
                            max_stride / tensor.size(0)) &&
         collapsible(tensor, 0, axis) && collapsible(tensor, axis + 1, tensor.ndim());
}
} // namespace infini::ops::cambricon
