#include <infini/ops/compat/generated.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"
#include "../../providers/nvidia/copy_guard.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_nvidia_copy(Registry &registry) {
  constexpr auto device = Device::Type::kNvidia;
  using Guarded = nvidia::copy_metadata::GuardedCopy<CudaCopy<Runtime<device>>,
      nvidia::copy_metadata::Upload::Always>;
  compat::Binding<Copy>::add<Guarded>(
      registry, "nvidia.cuda.f43_copy", device, 0, compat::legacy_interface_only);
}
}
