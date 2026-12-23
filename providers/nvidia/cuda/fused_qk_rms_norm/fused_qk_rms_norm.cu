#include <infini/ops/contracts/fused_qk_rms_norm.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
void register_fused_qk_rms_norm(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::FusedQkRmsNormSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.fused_qk_rms_norm", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_fused_qk_rms_norm, register_fused_qk_rms_norm)
