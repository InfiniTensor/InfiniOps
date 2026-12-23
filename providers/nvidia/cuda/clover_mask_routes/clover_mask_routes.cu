#include <infini/ops/contracts/clover_mask_routes.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_mask_routes/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
void register_clover_mask_routes(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverMaskRoutesSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.clover_mask_routes", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_clover_mask_routes, register_clover_mask_routes)
