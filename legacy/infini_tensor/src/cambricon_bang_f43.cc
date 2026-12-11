#include <infini/ops/compat/generated.h>

#include "native/cambricon/ops/add/kernel.h"
#include "native/cambricon/ops/rms_norm/rms_norm.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_cambricon_add(Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  compat::Binding<Add>::add<Operator<Add, device>>(
      registry, "cambricon.bang.f43_add", device, 0, compat::legacy_interface_only);
}

INFINIOPS_INTERNAL void register_infinitensor_cambricon_rms_norm(Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  compat::Binding<RmsNorm>::add<Operator<RmsNorm, device>>(
      registry, "cambricon.bang.f43_rms_norm", device, 0, compat::legacy_interface_only);
}
} // namespace infini::ops::sdk
