#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/rms_norm/submission.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kCambricon> : public RmsNorm {
public:
  Operator(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out), submission_(input.device(), ndim_) {}

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    submission_.run(stream_, workspace_, {out_shape_, out_strides_, input_strides_},
                    input, weight, out, eps);
  }

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

private:
  cambricon::RmsNormSubmission<false> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
using NativeRms = Operator<RmsNorm, Device::Type::kCambricon>;
void register_pilot(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  // Native preparation, execution, slot and capture=false remain unchanged.
  compat::add_pinned_overload<RmsNorm, NativeRms, compat::RmsNormOverload0, false>(
      registry, "RmsNorm", "pilot.cambricon.rms_norm.0", device, 0);
  // Registers a short prepare route only if the fixed class is constructible.
  // Full-prepared short execution uses the original Key's virtual method.
  compat::add_pinned_overload<RmsNorm, NativeRms, compat::RmsNormOverload1, false>(
      registry, "RmsNorm", "pilot.cambricon.rms_norm.0", device, 0);
}
} // namespace
struct pilot_cambricon_rms final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_pilot(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_rms)
