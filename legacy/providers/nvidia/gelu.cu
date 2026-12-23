#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/gelu/submission.h"

#include <cassert>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaGelu final : public Gelu {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Gelu` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Gelu` input and output dtypes must match");
    assert(input.device() == out.device() && "`Gelu` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Gelu` output must not have broadcasted dimensions");
    return input;
  }

public:
  NvidiaGelu(Tensor input, std::string approximate, Tensor out)
      : Gelu(input, approximate, out), tanh_approximation_(approximate_ == "tanh"),
        submission_(checked_input(input, out), out) {}
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, [[maybe_unused]] std::string approximate, Tensor out) const override {
    assert(approximate == approximate_ && "`Gelu` attributes changed after descriptor creation");
    submission_.run(static_cast<Backend::Stream>(stream_), input, out, {tanh_approximation_});
  }

private:
  const bool tanh_approximation_;
  cuda_style::GeluSubmission<Backend> submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_gelu_0, NvidiaGelu)
