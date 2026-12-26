#pragma once

#include "../common/runtime.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace infini::ops::cambricon {
// Keep the fixed Copy preparation and queue submission common to both APIs.
template <bool Strict> class CopySubmission {
public:
  CopySubmission(DataType input_dtype, const Tensor::Strides &broadcast_strides, const Tensor &out)
      : empty_(out.numel() == 0) {
    if (empty_)
      return;
    assert(std::all_of(broadcast_strides.begin(), broadcast_strides.end(),
                       [](auto stride) { return stride >= 0; }));
    const auto out_strides = out.strides();
    assert(std::all_of(out_strides.begin(), out_strides.end(), [](auto stride) { return stride >= 0; }));

    handle_ = cnnl::create_handle<Strict>();
    if (out.ndim() == 0) {
      const std::int64_t scalar = 1;
      input_ = cnnl::create_descriptor<Strict>(input_dtype, 1, &scalar, &scalar);
      out_ = cnnl::create_descriptor<Strict>(out.dtype(), 1, &scalar, &scalar);
    } else {
      const auto out_shape = out.shape();
      std::vector<std::int64_t> shape(out_shape.begin(), out_shape.end());
      std::vector<std::int64_t> input_stride(broadcast_strides.begin(), broadcast_strides.end());
      std::vector<std::int64_t> out_stride(out_strides.begin(), out_strides.end());
      const auto rank = static_cast<int>(shape.size());
      if constexpr (Strict) {
        // Copy from a packed transposed view into a slice of interleaved
        // rows. Reindex both descriptors together so CNNL sees a dense
        // input and one pitched output, without staging the full tensor.
        if (rank == 4 && input_dtype == DataType::kBFloat16 && shape[0] == 1 &&
            shape[1] > 1 && shape[2] > 1 && shape[3] >= 64 && shape[3] <= 256 &&
            out.numel() >= 32768 &&
            out.numel() <= std::numeric_limits<int>::max() &&
            input_stride[3] == 1 && input_stride[1] == shape[3] &&
            input_stride[2] == shape[1] * shape[3] && out_stride[3] == 1 &&
            out_stride[1] == shape[3] && out_stride[2] > input_stride[2]) {
          std::swap(shape[1], shape[2]);
          std::swap(input_stride[1], input_stride[2]);
          std::swap(out_stride[1], out_stride[2]);
        }
      }
      input_ = cnnl::create_descriptor<Strict>(input_dtype, rank, shape.data(), input_stride.data());
      out_ = cnnl::create_descriptor<Strict>(out.dtype(), rank, shape.data(), out_stride.data());
    }
    cnnl::check<Strict>(cnnlGetCopyWorkspaceSize(handle_.get(), input_.get(), out_.get(),
                                                 &workspace_size_) == CNNL_STATUS_SUCCESS,
                        "cnnlGetCopyWorkspaceSize");
    if constexpr (!Strict)
      default_workspace_ = cnnl::allocate<false>(workspace_size_);
  }

  std::size_t workspace_size_in_bytes() const { return workspace_size_; }

  void execute(void *queue, void *workspace, std::size_t supplied_bytes,
               const Tensor &input, const Tensor &out) const {
    if (empty_)
      return;
    cnnl::check<Strict>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(queue)) == CNNL_STATUS_SUCCESS,
                        "cnnlSetQueue");
    if constexpr (!Strict) {
      if (!workspace) {
        workspace = default_workspace_.get();
        supplied_bytes = workspace_size_in_bytes();
      }
    }
    cnnl::check<Strict>(!workspace_size_in_bytes() ||
                            (workspace && supplied_bytes >= workspace_size_in_bytes()),
                        "Cambricon Copy requires a sufficiently large workspace");
    cnnl::check<Strict>(cnnlCopy_v2(handle_.get(), input_.get(), input.data(), out_.get(),
                                   const_cast<void *>(out.data()),
                                   workspace,
                                   workspace_size_) == CNNL_STATUS_SUCCESS, "cnnlCopy_v2");
  }

private:
  std::size_t workspace_size_ = 0;
  cnnl::DeviceBuffer default_workspace_;
  cnnl::Handle handle_;
  cnnl::Descriptor input_, out_;
  bool empty_;
};
} // namespace infini::ops::cambricon
