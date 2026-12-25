#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/common/native_backend.h"
#include "../../../providers/ascend/aclnn/cat/execution.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kAscend> : public Cat {
public:
  Operator(const std::vector<Tensor> tensors, const int64_t dim, Tensor out)
      : Cat(tensors, dim, out), execution_(tensors, dim_, out) {}

  void operator()(const std::vector<Tensor> tensors, const int64_t,
                  Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), tensors, out);
  }

private:
  ascend::aclnn::CatExecution<false> execution_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.cat.0";
using Native = Operator<Cat, device>;

void register_cat(sdk::Registry &registry) {
  compat::add_overload<Cat, Native, compat::CatOverload0>(
      registry, "Cat", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_cat final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cat(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_cat)
