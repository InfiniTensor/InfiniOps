#include "triangular.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_tril_0(Registry &registry) {
  compat::add_overload<Tril, NvidiaTriangular<Tril, false>, compat::TrilOverload0>(
      registry, "Tril", "lm.native.nvidia.tril.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace infini::ops::sdk
