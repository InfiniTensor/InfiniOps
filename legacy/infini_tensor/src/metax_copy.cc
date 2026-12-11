#include <infini/ops/compat/generated.h>
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_metax_copy(Registry &registry) {
  constexpr auto device = Device::Type::kMetax;
  static constexpr char id[] = "metax.maca.f43_copy";
  using Routes = compat::fixed_import::PinnedOperator<
      id, Copy, CudaCopy<Runtime<device>>, device, 0>;
  compat::fixed_import::Assembly<Routes>::attach(registry);
}
} // namespace infini::ops::sdk
