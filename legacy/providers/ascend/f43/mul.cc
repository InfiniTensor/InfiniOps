#include <infini/ops/compat/generated.h>

#include "../../../../providers/ascend/aclnn/common/f43/backend.h"
#include "../../../../providers/ascend/aclnn/pointwise/mul_submission.h"

namespace infini::ops {
namespace {
class FrozenMul : public Mul {
public:
  FrozenMul(const Tensor input, const Tensor other, Tensor out)
      : Mul(input, other, out), execution_(input, other, out) {}

  void operator()(const Tensor input, const Tensor other, Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), input, other, out);
  }

private:
  ascend::aclnn::DescriptorExecution<ascend::aclnn::MulSubmissionFor<ascend::aclnn::FrozenTensorBackend>, true> execution_;
};
} // namespace
namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_mul(Registry &registry) {
  compat::add_overload<Mul, FrozenMul, compat::MulOverload0>(
      registry, "Mul", "ascend.f43.mul", Device::Type::kAscend, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
