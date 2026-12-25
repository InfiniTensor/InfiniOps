#include <infini/ops/contracts/block_history_attention.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/block_history_attention/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_block_history_attention final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_block_history_attention::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::BlockHistoryAttentionSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.block_history_attention", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_block_history_attention)
