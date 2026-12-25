#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/fused_add_rms_norm/submission.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kCambricon> : public FusedAddRmsNorm
{
public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  Operator(Tensor input, Tensor residual, const std::optional<Tensor> weight,
           float epsilon)
      : FusedAddRmsNorm(input, residual, weight, epsilon), submission_(input.device()) {}

  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float epsilon) const override {
    submission_.run(stream_, {num_tokens_, dim_, input_strides_[input_strides_.size() - 2],
                             residual_strides_[residual_strides_.size() - 2]},
                    input, residual, weight, epsilon);
  }

  std::size_t workspace_size_in_bytes() const override { return 0; }

private:
  cambricon::FusedAddRmsNormSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_legacy_fused_add_rms_norm(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<FusedAddRmsNorm, device>;
  compat::add_overload<FusedAddRmsNorm, Native, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", "pilot.cambricon.fused_add_rms_norm.0",
      device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_fused_add_rms_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_legacy_fused_add_rms_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_fused_add_rms_norm)
