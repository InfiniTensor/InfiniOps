#include <infini/ops/compat/generated.h>

#include "../../../../providers/ascend/aclnn/common/f43/backend.h"
#include "../../../../providers/ascend/aclnn/add_v2/execution.h"

namespace infini::ops {
namespace {
class FrozenAdd : public Add {
public:
  FrozenAdd(const Tensor input, const Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), execution_(input, other, out, alpha) {}
  FrozenAdd(const Tensor input, const Tensor other, Tensor out)
      : FrozenAdd(input, other, 1.0, out) {}

  void operator()(const Tensor input, const Tensor other, double, Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), input, other, out);
  }

private:
  ascend::aclnn::AddExecution<false, ascend::aclnn::FrozenTensorBackend> execution_;
};
} // namespace
namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_add(Registry &registry) {
  compat::add_overload<Add, FrozenAdd, compat::AddOverload0>(
      registry, "Add", "ascend.f43.add", Device::Type::kAscend, 0, compat::legacy_interface_only);
  compat::add_overload<Add, FrozenAdd, compat::AddOverload1>(
      registry, "Add", "ascend.f43.add", Device::Type::kAscend, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
