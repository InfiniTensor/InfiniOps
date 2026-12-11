#include <infini/ops/compat/generated.h>

#include "../../../../providers/ascend/aclnn/common/f43/backend.h"
#include "../../../../providers/ascend/aclnn/matmul/submission.h"

namespace infini::ops {

namespace {
class FrozenMatmul : public Matmul {
 public:
  FrozenMatmul(const Tensor input, const Tensor other, Tensor out)
      : Matmul(input, other, out), execution_(input, other, out) {}

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), input, other, out);
  }

 private:
  using Submission = ascend::aclnn::MatmulSubmission<ascend::aclnn::FrozenTensorBackend>;
  ascend::aclnn::DescriptorExecution<Submission, true> execution_;
};

} // namespace
namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_matmul(Registry &registry) {
  compat::add_overload<Matmul, FrozenMatmul, compat::MatmulOverload0>(
      registry, "Matmul", "ascend.f43.matmul", Device::Type::kAscend, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
