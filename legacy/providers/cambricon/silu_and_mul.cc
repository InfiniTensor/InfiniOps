#include "native/cambricon/ops/silu_and_mul/kernel.h"
#include <infini/ops/compat/generated.h>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

void register_silu_and_mul(sdk::Registry &registry) {
  using Native = Operator<SiluAndMul, device>;
  compat::add_overload<SiluAndMul, Native, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "pilot.cambricon.silu_and_mul.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(pilot_cambricon_silu_and_mul, register_silu_and_mul)
