#include <infini/ops/contracts/clover_block_conv1d.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_block_conv1d/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_clover_block_conv1d final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_clover_block_conv1d::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverBlockConv1dSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.clover_block_conv1d", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_clover_block_conv1d)
