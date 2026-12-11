#include <infini/ops/compat/generated.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_nvidia_copy(Registry &registry) {
  constexpr auto device = Device::Type::kNvidia;
  compat::Binding<Copy>::add<CudaCopy<Runtime<device>>>(
      registry, "nvidia.cuda.f43_copy", device, 0, compat::legacy_interface_only);
}
}
