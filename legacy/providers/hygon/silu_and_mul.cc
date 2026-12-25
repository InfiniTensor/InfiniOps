#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/silu_and_mul/submission.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kHygon> : public SiluAndMul {
public:
  Operator(const Tensor input, Tensor out) : SiluAndMul(input, out), submission_(input, out) {}

  void operator()(const Tensor input, Tensor out) const override {
    submission_.run(static_cast<hygon::SiluAndMulRuntime::Stream>(stream_), input, out);
  }

private:
  hygon::SiluAndMulSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

void register_silu_and_mul(sdk::Registry &registry) {
  compat::add_overload<SiluAndMul, Operator<SiluAndMul, device>, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "pilot.hygon.silu_and_mul.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_silu_and_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_silu_and_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_silu_and_mul)
