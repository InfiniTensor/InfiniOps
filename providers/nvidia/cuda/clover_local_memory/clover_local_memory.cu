#include <infini/ops/contracts/clover_local_memory.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_local_memory/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_clover_local_memory final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_clover_local_memory::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverLocalMemorySubmission<Backend>, Backend>(
      registry, "nvidia.cuda.clover_local_memory", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_clover_local_memory)
