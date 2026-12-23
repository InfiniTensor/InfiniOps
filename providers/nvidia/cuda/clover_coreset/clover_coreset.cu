#include <infini/ops/contracts/clover_coreset.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_coreset/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
void register_clover_coreset(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverCoresetSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.clover_coreset", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_clover_coreset, register_clover_coreset)
