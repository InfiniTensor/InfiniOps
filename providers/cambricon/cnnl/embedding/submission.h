#pragma once

#include "launch.h"
#include "../common/runtime.h"

#include <optional>
#include <vector>

namespace infini::ops::cambricon::embedding {
struct Layout {
  const Tensor::Shape &input_shape, &weight_shape, &output_shape;
  const Tensor::Strides &input_strides, &weight_strides, &output_strides;
};

template <bool Strict> class Submission {
public:
  Submission(const Tensor &input, const Tensor &weight, const Tensor &out,
             const Layout &layout, std::size_t indices, bool renorm)
      : indices_(indices), rows_(weight.size(0)), width_(weight.size(1)),
        contiguous_(input.ndim() > 0 && rows_ > 0 && input.IsContiguous() &&
                    weight.IsContiguous() && out.IsContiguous()) {
    const bool custom = !contiguous_;
    if (renorm || custom)
      workspace_size_ = embedding_detail::VisitedOffset(input.ndim()) +
                        (renorm ? rows_ * sizeof(std::int32_t) : 0);
    if constexpr (Strict) {
      if (!indices_ || !width_)
        return;
    }
    [[maybe_unused]] const auto clusters =
        cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount, input.device().index());
    [[maybe_unused]] const auto cores =
        cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster, input.device().index());
    if constexpr (Strict) {
      if (clusters != cnrtSuccess || cores != cnrtSuccess)
        throw std::runtime_error("Cambricon Embedding could not query launch configuration");
    }
    if (contiguous_) {
      handle_ = cnnl::create_handle<Strict>();
      in_ = descriptor(input.dtype(), layout.input_shape, layout.input_strides);
      table_ = descriptor(weight.dtype(), layout.weight_shape, layout.weight_strides);
      out_ = descriptor(out.dtype(), layout.output_shape, layout.output_strides);
    }
    if constexpr (!Strict)
      default_workspace_ = cnnl::allocate<false>(workspace_size_);
  }

  std::size_t workspace_size_in_bytes() const { return workspace_size_; }

  void run(void *stream, void *workspace, std::size_t supplied_bytes,
           const Layout &layout, const Tensor &input, const Tensor &weight,
           const std::optional<double> &max_norm, double norm_type,
           void *output) const {
    if (!indices_ || !width_)
      return;
    const auto queue = static_cast<cnrtQueue_t>(stream);
    if (max_norm || !contiguous_) {
      if constexpr (!Strict) {
        if (!workspace) {
          workspace = default_workspace_.get();
          supplied_bytes = workspace_size_;
        }
      }
      cnnl::check<Strict>(workspace && supplied_bytes >= workspace_size_,
                        "Cambricon Embedding requires a sufficiently large workspace");
      EmbeddingKernelLaunch(
          workspace, input.dtype(), weight.dtype(), cores_, clusters_, queue, output,
          input.data(), const_cast<void *>(weight.data()), indices_, layout.input_shape.size(),
          layout.input_shape.data(), layout.input_strides.data(), layout.output_strides.data(),
          layout.weight_strides[0], layout.weight_strides[1], width_, rows_,
          max_norm.has_value(), static_cast<float>(max_norm.value_or(0.0)),
          static_cast<float>(norm_type), !contiguous_);
    }
    if (!contiguous_)
      return;
    cnnl::check<Strict>(cnnlSetQueue(handle_.get(), queue) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    // Padding affects gradients. CNNL would zero a forward row for nonnegative padding.
    cnnl::check<Strict>(cnnlEmbeddingForward_v2(
                            handle_.get(), table_.get(), weight.data(), in_.get(), input.data(),
                            -1, nullptr, nullptr, out_.get(), output) == CNNL_STATUS_SUCCESS,
                        "cnnlEmbeddingForward_v2");
  }

private:
  static cnnl::Descriptor descriptor(DataType dtype, const Tensor::Shape &shape,
                                     const Tensor::Strides &strides) {
    const std::vector<std::int64_t> dims(shape.begin(), shape.end());
    const std::vector<std::int64_t> offsets(strides.begin(), strides.end());
    return cnnl::create_descriptor<Strict>(dtype, static_cast<int>(dims.size()),
                                          dims.data(), offsets.data());
  }

  std::size_t indices_, rows_, width_, workspace_size_ = 0;
  bool contiguous_;
  int cores_ = 0, clusters_ = 0;
  cnnl::DeviceBuffer default_workspace_;
  cnnl::Handle handle_;
  cnnl::Descriptor in_, table_, out_;
};
} // namespace infini::ops::cambricon::embedding
