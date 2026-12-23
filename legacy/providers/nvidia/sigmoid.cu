#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/sigmoid/submission.h"

#include <cassert>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaSigmoid final : public Sigmoid {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Sigmoid` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Sigmoid` input and output dtypes must match");
    assert(input.device() == out.device() && "`Sigmoid` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Sigmoid` output must not have broadcasted dimensions");
    return input;
  }

public:
  NvidiaSigmoid(Tensor input, Tensor out)
      : Sigmoid(input, out), submission_(checked_input(input, out), out) {}
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SigmoidSubmission<Backend> submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_sigmoid_0, NvidiaSigmoid)
