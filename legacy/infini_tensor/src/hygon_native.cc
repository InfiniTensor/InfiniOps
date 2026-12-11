#include <infini/ops/compat/generated.h>

#include "../../providers/hygon/elementwise_adapters.h"

namespace infini::ops::sdk {

INFINIOPS_INTERNAL void register_infinitensor_hygon_native(Registry &registry) {
  constexpr auto device = Device::Type::kHygon;
  compat::Binding<Add>::add<compat::HygonAddAdapter>(
      registry, "hygon.dtk.legacy_add", device, 0, compat::legacy_interface_only);
  compat::Binding<RmsNorm>::add<compat::HygonRmsNormAdapter>(
      registry, "hygon.dtk.legacy_rms_norm", device, 0, compat::legacy_interface_only);
}

} // namespace infini::ops::sdk
