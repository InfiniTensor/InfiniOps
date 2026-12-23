#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/nvidia/cuda/plan_metadata.h"
#include "../../../providers/common/cuda_style/relu/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaRelu final : public Relu {
public:
  NvidiaRelu(Tensor input, Tensor out) : Relu(input, out), submission_(input, out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out,
                    [&] { return NeedsInputCopy(input, out); });
  }

private:
  cuda_style::ReluSubmission<Backend, nvidia::PlanMetadata> submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_relu_0, NvidiaRelu)
