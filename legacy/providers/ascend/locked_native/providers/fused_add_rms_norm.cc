#include <infini/ops/compat/generated.h>

#include "../../../../../providers/ascend/aclnn/fused_add_rms_norm/submission.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kAscend> : public FusedAddRmsNorm {
public:
  Operator(Tensor input, Tensor residual, const std::optional<Tensor> weight,
           float epsilon)
      : FusedAddRmsNorm(input, residual, weight, epsilon),
        submission_(input, residual, weight) {}

  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float epsilon) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, residual, weight, epsilon);
  }

private:
  ascend::aclnn::FusedAddRmsNormSubmission<false> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.fused_add_rms_norm.0";
using Native = Operator<FusedAddRmsNorm, device>;

void register_fused_add_rms_norm(sdk::Registry &registry) {
  compat::add_overload<FusedAddRmsNorm, Native, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_fused_add_rms_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fused_add_rms_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_fused_add_rms_norm)
