#pragma once
#include <base/cat.h>
#include <infini/ops/contracts/copy.h>
#include <cuda_runtime_api.h>
#include <algorithm>

namespace infini::ops::nvidia_cat_detail {
void LaunchAxis0Bytes(const void *, const void *, void *, std::size_t, std::size_t, cudaStream_t);
}
namespace infini::ops::lm_cat {
// Both compatibility and modern views select this one physical provider.
// The byte kernel is unchanged. Other layouts prepare typed Copy plans once,
// never call the legacy Copy interface and never select a fallback after work.
class Nvidia final : public Cat {
public:
  static bool supports(const std::vector<Tensor> &inputs, int64_t dim, Tensor out) {
    return out.device().type() == Device::Type::kNvidia && Cat::supports(inputs, dim, out);
  }
  Nvidia(const std::vector<Tensor> inputs, int64_t dim, Tensor out) : Cat(inputs, dim, out) {
    if (!supports(inputs, dim, out))
      throw std::invalid_argument("NVIDIA Cat metadata or Copy provider unsupported");
    fast_ = dim_ == 0 && inputs.size() == 2 && out.numel() && inputs[0].numel() &&
        inputs[1].numel() && out.IsContiguous() && inputs[0].IsContiguous() && inputs[1].IsContiguous();
    if (fast_) {
      first_bytes_ = inputs[0].numel() * out.element_size();
      total_bytes_ = out.numel() * out.element_size();
      return;
    }
    const auto slices = output_slices(inputs, out);
    Context context(out.device());
    const Policy child{"lm.native.nvidia.copy.0:" + std::string(contracts::Copy::hash)};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      children_.push_back(sdk::global_registry().prepare<contracts::Copy>(
          context, {inputs[i], slices[i]}, {false}, child));
      capture_ = capture_ && children_.back().capture_safe();
      workspace_bytes_ = std::max(workspace_bytes_, children_.back().workspace_size_in_bytes());
    }
    child_owners_.resize(children_.size());
  }
  void bind_imported_context(const Context &context) {
    preserve_child_owners_ = false;
    OperatorBase::bind_imported_context(context);
  }
  void bind_legacy_context(const Context &context, const compat::InvocationState &state) {
    preserve_child_owners_ = true;
    OperatorBase::bind_legacy_context(context, state);
  }
  bool capture_safe() const override { return fast_ || capture_; }
  std::size_t workspace_size_in_bytes() const override { return workspace_bytes_; }
  void operator()(const std::vector<Tensor> inputs, int64_t, Tensor out) const override {
    if (fast_) {
      nvidia_cat_detail::LaunchAxis0Bytes(inputs[0].data(), inputs[1].data(), out.data(),
          first_bytes_, total_bytes_, static_cast<cudaStream_t>(stream_));
      return;
    }
    const auto slices = output_slices(inputs, out);
    // Preserve the old composite's child stream/workspace view, including a
    // caller Handle Clone override. No dynamic Handle is retained by children.
    const auto context = handle_ptr_ ? compat::context(*handle_ptr_, out.device())
                                    : execution_context(out.device());
    for (std::size_t i = 0; i < children_.size(); ++i) {
      // A legacy prepared child used to retain its dynamic Handle Clone.
      // Preserve replacement/failure/lifetime timing without legacy op calls.
      if (preserve_child_owners_ && handle_ptr_) {
        auto replacement = handle_ptr_->Clone();
        child_owners_[i] = std::move(replacement);
      }
      children_[i].call(context, {inputs[i], slices[i]});
    }
  }
private:
  std::vector<Tensor> output_slices(const std::vector<Tensor> &inputs, Tensor out) const {
    std::vector<Tensor> slices;
    slices.reserve(inputs.size());
    std::size_t offset = 0;
    for (const auto &input : inputs) {
      void *data = out.data();
      if (input.numel()) data = static_cast<std::byte *>(data) + offset * out.stride(dim_) * out.element_size();
      slices.emplace_back(data, input.shape(), out.dtype(), out.device(), out.strides());
      offset += input.size(dim_);
    }
    return slices;
  }
  // Owners outlive prepared native child resources during destruction.
  mutable std::vector<std::unique_ptr<Handle>> child_owners_;
  mutable std::vector<sdk::Plan<contracts::Copy>> children_;
  bool fast_ = false, capture_ = true;
  bool preserve_child_owners_ = false;
  std::size_t first_bytes_ = 0, total_bytes_ = 0, workspace_bytes_ = 0;
};
} // namespace infini::ops::lm_cat
