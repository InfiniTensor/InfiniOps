#include <infini/ops/compat/generated.h>

#include "../../../../providers/ascend/aclnn/common/f43/backend.h"
#include "../../../../providers/ascend/aclnn/cat/execution.h"

namespace infini::ops {
namespace {
class FrozenCat : public Cat {
public:
  FrozenCat(const std::vector<Tensor> tensors, int64_t dim, Tensor out)
      : Cat(tensors, dim, out), execution_(tensors, dim_, out) {}

  void operator()(const std::vector<Tensor> tensors, int64_t, Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), tensors, out);
  }

private:
  ascend::aclnn::CatExecution<false, ascend::aclnn::FrozenTensorBackend, true> execution_;
};
} // namespace
namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_cat(Registry &registry) {
  compat::add_overload<Cat, FrozenCat, compat::CatOverload0>(
      registry, "Cat", "ascend.f43.cat", Device::Type::kAscend, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
