#include <infini/ops/contracts/block_topk_top_p_mask.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/block_topk_top_p_mask/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_block_topk_top_p_mask final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_block_topk_top_p_mask::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::BlockTopkTopPMaskSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.block_topk_top_p_mask", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_block_topk_top_p_mask)
