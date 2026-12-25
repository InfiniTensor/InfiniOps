#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/pointwise/execution.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kAscend> : public Mul {
public:
  Operator(const Tensor input, const Tensor other, Tensor out)
      : Mul(input, other, out), submission_(input, other, out) {}

  void operator()(const Tensor input, const Tensor other, Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, other, out);
  }

private:
  ascend::aclnn::DescriptorExecution<ascend::aclnn::MulSubmission, true> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.mul.0";
using Native = Operator<Mul, device>;

void register_mul(sdk::Registry &registry) {
  compat::add_overload<Mul, Native, compat::MulOverload0>(
      registry, "Mul", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_mul)
