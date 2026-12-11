#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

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

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_sigmoid_0(Registry &registry) {
  compat::add_overload<Sigmoid, NvidiaSigmoid, compat::SigmoidOverload0>(
      registry, "Sigmoid", "lm.native.nvidia.sigmoid.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
