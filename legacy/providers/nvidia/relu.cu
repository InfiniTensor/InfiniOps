#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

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

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_relu_0(Registry &registry) {
  compat::add_overload<Relu, NvidiaRelu, compat::ReluOverload0>(
      registry, "Relu", "lm.native.nvidia.relu.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
