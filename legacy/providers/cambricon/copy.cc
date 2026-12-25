#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/cnnl/copy/submission.h"

namespace infini::ops {
template <>
class Operator<Copy, Device::Type::kCambricon> : public Copy {
public:
  Operator(Tensor input, bool non_blocking, Tensor out)
      : Copy(input, non_blocking, out), submission_(input_type_, input_strides_, out) {}

  void operator()(Tensor input, bool /*non_blocking*/, Tensor out) const override {
    submission_.execute(stream_, workspace_, workspace_size_in_bytes_, input, out);
  }

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

private:
  cambricon::CopySubmission<false> submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_copy(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<Copy, device>;
  compat::add_overload<Copy, Native, compat::CopyOverload0>(
      registry, "Copy", "pilot.cambricon.copy.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_copy final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_copy(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_copy)
