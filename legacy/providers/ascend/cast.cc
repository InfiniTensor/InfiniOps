#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/pointwise/execution.h"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kAscend> : public Cast {
public:
  Operator(const Tensor input, Tensor out) : Cast(input, out), submission_(input, out) {}

  void operator()(const Tensor input, Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, out);
  }

private:
  ascend::aclnn::DescriptorExecution<ascend::aclnn::CastSubmission, true> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.cast.0";
using Native = Operator<Cast, device>;

void register_cast(sdk::Registry &registry) {
  compat::add_overload<Cast, Native, compat::CastOverload0>(
      registry, "Cast", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_cast final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cast(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_cast)
