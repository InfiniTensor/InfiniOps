#include "../../common/direct_registration.h"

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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_quick_gelu_0, NvidiaQuickGelu)
