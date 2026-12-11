#pragma once

#include <infini/ops/contracts/copy.h>

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace infini::ops::nvidia_cat {

INFINIOPS_INTERNAL void LaunchAxis0Bytes(const void *first, const void *second,
                                        void *out, std::size_t first_bytes,
                                        std::size_t total_bytes, cudaStream_t stream);

inline std::int64_t axis(std::int64_t dim, const Tensor &out) {
  return dim < 0 ? dim + static_cast<std::int64_t>(out.ndim()) : dim;
}

inline bool fast_path(const std::vector<Tensor> &inputs, const Tensor &out,
                      std::int64_t dim) {
  return dim == 0 && inputs.size() == 2 && out.numel() && inputs[0].numel() &&
         inputs[1].numel() && out.IsContiguous() && inputs[0].IsContiguous() &&
         inputs[1].IsContiguous();
}

inline std::vector<Tensor> output_slices(const std::vector<Tensor> &inputs,
                                         const Tensor &out, std::int64_t dim) {
  std::vector<Tensor> slices;
  slices.reserve(inputs.size());
  std::size_t offset = 0;
  for (const auto &input : inputs) {
    auto *data = static_cast<std::byte *>(const_cast<void *>(out.data()));
    if (data && input.numel())
      data += offset * out.stride(dim) * out.element_size();
    slices.emplace_back(data, input.shape(), out.dtype(), out.device(), out.strides());
    offset += input.size(dim);
  }
  return slices;
}

inline Policy frozen_copy_policy() {
  return Policy{"lm.native.nvidia.copy.0:" + std::string(contracts::Copy::hash)};
}

class Submission {
public:
  Submission(const sdk::Registry &registry, const Context &context,
             const std::vector<Tensor> &inputs, const Tensor &out, std::int64_t dim,
             const Policy &copy)
      : dim_(axis(dim, out)), fast_(fast_path(inputs, out, dim_)) {
    if (fast_) {
      first_bytes_ = inputs[0].numel() * out.element_size();
      total_bytes_ = out.numel() * out.element_size();
      return;
    }
    const auto slices = output_slices(inputs, out, dim_);
    children_.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      children_.push_back(registry.prepare<contracts::Copy>(
          context, {inputs[i], slices[i]}, {false}, copy));
      capture_ = capture_ && children_.back().capture_safe();
      workspace_bytes_ = std::max(workspace_bytes_, children_.back().workspace_size_in_bytes());
    }
  }

  bool capture_safe() const { return capture_; }
  std::size_t workspace_size_in_bytes() const { return workspace_bytes_; }
  std::size_t child_count() const { return children_.size(); }

  bool launch_if_fast(cudaStream_t stream, const std::vector<Tensor> &inputs,
                      const Tensor &out) const {
    if (!fast_)
      return false;
    LaunchAxis0Bytes(inputs[0].data(), inputs[1].data(), const_cast<void *>(out.data()),
                     first_bytes_, total_bytes_, stream);
    return true;
  }

  template <bool Preflight, class BeforeChild>
  void run_children(const Context &context, const std::vector<Tensor> &inputs,
                    const Tensor &out, BeforeChild before_child) {
    const auto slices = output_slices(inputs, out, dim_);
    if constexpr (Preflight)
      for (std::size_t i = 0; i < children_.size(); ++i)
        children_[i].validate_execution(context, {inputs[i], slices[i]});
    for (std::size_t i = 0; i < children_.size(); ++i) {
      before_child(i);
      if constexpr (Preflight)
        children_[i].run(context, {inputs[i], slices[i]});
      else
        children_[i].call(context, {inputs[i], slices[i]});
    }
  }

private:
  std::int64_t dim_;
  bool fast_;
  bool capture_ = true;
  std::size_t first_bytes_ = 0, total_bytes_ = 0, workspace_bytes_ = 0;
  std::vector<sdk::Plan<contracts::Copy>> children_;
};

} // namespace infini::ops::nvidia_cat
