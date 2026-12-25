#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/silu_and_mul/submission.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kAscend> : public SiluAndMul
{
public:
  Operator(const Tensor input, Tensor out) : SiluAndMul(input, out), submission_(input, out) {}

  void operator()(const Tensor input, Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, out,
                    {out_shape_.data(), out_shape_.size()});
  }

private:
  ascend::aclnn::SiluAndMulSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

void register_silu_and_mul(sdk::Registry &registry) {
  compat::add_overload<SiluAndMul, Operator<SiluAndMul, device>, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "pilot.ascend.silu_and_mul.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_silu_and_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_silu_and_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_silu_and_mul)
