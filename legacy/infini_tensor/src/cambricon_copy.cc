#include <infini/ops/compat/generated.h>

#include "native/cambricon/ops/copy/cnnl.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_cambricon_copy(Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  compat::Binding<Copy>::add<Operator<Copy, device>>(
      registry, "cambricon.cnnl.f43_copy", device, 0, compat::legacy_interface_only);
}
}
