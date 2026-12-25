#include <infini/ops/contracts/masked_update_rows.h>
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../common/direct_stream.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/masked_update_rows/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kNvidia>;
struct nvidia_cuda_masked_update_rows final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_masked_update_rows::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::MaskedUpdateRowsSubmission<Backend>, Backend>(
      registry, "nvidia.cuda.masked_update_rows", nvidia::owns_direct_stream);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_masked_update_rows)
