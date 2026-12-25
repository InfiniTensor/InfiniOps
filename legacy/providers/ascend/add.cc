#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/common/native_backend.h"
#include "../../../providers/ascend/aclnn/add/execution.h"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kAscend> final : public Add {
public:
  Operator(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), submission_(input, other, out, alpha) {}

  Operator(Tensor input, Tensor other, Tensor out)
      : Operator(input, other, 1.0, out) {}

  void operator()(Tensor input, Tensor other, double, Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, other, out);
  }

private:
  ascend::aclnn::AddExecution<false> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
using Native = Operator<Add, device>;
constexpr char provider_id[] = "pilot.ascend.add.0";

void register_add(sdk::Registry &registry) {
  compat::add_overload<Add, Native, compat::AddOverload0>(
      registry, "Add", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Add, Native, compat::AddOverload1>(
      registry, "Add", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_add)
