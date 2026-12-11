#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/quick_gelu/submission.h"

#include <functional>

namespace infini::ops {
namespace {
class NvidiaQuickGelu final : public QuickGelu {
public:
  static bool supports(Tensor input, Tensor out) {
    return nvidia_quick_gelu::Submission::supports(input, out);
  }

  NvidiaQuickGelu(Tensor input, Tensor out)
      : QuickGelu(input, out), submission_(input, out) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor out) const override {
    const std::equal_to<Tensor> same;
    if (!same(input, input_meta_) || !same(out, out_meta_))
      throw std::invalid_argument("NVIDIA QuickGelu call metadata or alias changed after Make");
    submission_.run(static_cast<cudaStream_t>(stream_), input, out);
  }

private:
  nvidia_quick_gelu::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_quick_gelu_0(Registry &registry) {
  compat::add_overload<QuickGelu, NvidiaQuickGelu, compat::QuickGeluOverload0>(
      registry, "QuickGelu", "lm.native.nvidia.quick_gelu.0",
      Device::Type::kNvidia, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
