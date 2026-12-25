#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/copy/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

class LegacyCopy final : public Copy {
public:
  LegacyCopy(Tensor input, bool non_blocking, Tensor out)
      : Copy(input, non_blocking, out), submission_(input, out) {}

  void operator()(Tensor input, bool, Tensor out) const override {
    if (output_size_ == 0)
      return;
    submission_.run(static_cast<aclrtStream>(stream_), input, out);
  }

private:
  ascend::aclnn::CopyExecution<false> submission_;
};

void register_copy(sdk::Registry &registry) {
  compat::add_overload<Copy, LegacyCopy, compat::CopyOverload0>(
      registry, "Copy", "pilot.ascend.copy.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_copy final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_copy(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_copy)
