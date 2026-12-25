#include <infini/ops/compat/generated.h>

#include "../../../providers/metax/maca/silu_and_mul/submission.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kMetax> : public SiluAndMul {
public:
  Operator(const Tensor input, Tensor out) : SiluAndMul(input, out), submission_(input, out) {}

  void operator()(const Tensor input, Tensor out) const override {
    submission_.run(static_cast<mcStream_t>(stream_), input, out);
  }

private:
  metax::SiluAndMulSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;

void register_silu_and_mul(sdk::Registry &registry) {
  compat::add_overload<SiluAndMul, Operator<SiluAndMul, device>, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "pilot.metax.silu_and_mul.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_silu_and_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_silu_and_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_silu_and_mul)
