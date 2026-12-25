#include <infini/ops/contracts/update_id_mask.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/update_id_mask/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_update_id_mask final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_update_id_mask::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::UpdateIdMaskSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.update_id_mask", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_update_id_mask)
