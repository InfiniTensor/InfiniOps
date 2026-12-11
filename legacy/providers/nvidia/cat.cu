#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/cat/submission.h"

namespace infini::ops {
namespace {
class NvidiaCat final : public Cat {
public:
  static bool supports(const std::vector<Tensor> &inputs, std::int64_t dim, Tensor out) {
    return out.device().type() == Device::Type::kNvidia && Cat::supports(inputs, dim, out);
  }

  NvidiaCat(std::vector<Tensor> inputs, std::int64_t dim, Tensor out)
      : Cat(inputs, dim, out),
        submission_(sdk::global_registry(), Context(out.device()),
                    checked_inputs(inputs, dim, out), out, dim_, nvidia_cat::frozen_copy_policy()) {
    child_owners_.resize(submission_.child_count());
  }

  void bind_legacy_context(const Context &context, const compat::InvocationState &state) {
    OperatorBase::bind_legacy_context(context, state);
  }

  bool capture_safe() const override { return submission_.capture_safe(); }
  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void operator()(std::vector<Tensor> inputs, std::int64_t, Tensor out) const override {
    if (submission_.launch_if_fast(static_cast<cudaStream_t>(stream_), inputs, out))
      return;
    const auto context = handle_ptr_ ? compat::context(*handle_ptr_, out.device())
                                    : execution_context(out.device());
    submission_.run_children<false>(context, inputs, out, [&](std::size_t index) {
      // Match the old composite's order and lifetime when the caller supplies
      // a Handle subclass with a custom Clone.
      if (handle_ptr_)
        child_owners_[index] = handle_ptr_->Clone();
    });
  }

private:
  static const std::vector<Tensor> &checked_inputs(const std::vector<Tensor> &inputs,
                                                  std::int64_t dim, const Tensor &out) {
    if (!supports(inputs, dim, out))
      throw std::invalid_argument("NVIDIA Cat metadata or Copy provider unsupported");
    return inputs;
  }

  // Child resources are destroyed before the cloned owners.
  mutable std::vector<std::unique_ptr<Handle>> child_owners_;
  mutable nvidia_cat::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_cat_0(Registry &registry) {
  compat::add_overload<Cat, NvidiaCat, compat::CatOverload0>(
      registry, "Cat", "lm.native.nvidia.cat.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
