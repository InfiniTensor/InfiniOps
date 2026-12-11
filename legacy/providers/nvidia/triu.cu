#include "triangular.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_triu_0(Registry &registry) {
  compat::add_overload<Triu, NvidiaTriangular<Triu, true>, compat::TriuOverload0>(
      registry, "Triu", "lm.native.nvidia.triu.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace infini::ops::sdk
