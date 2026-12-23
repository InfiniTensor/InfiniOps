#include <infini/ops/contracts/clover_local_memory.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_local_memory/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
void register_clover_local_memory(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverLocalMemorySubmission<Backend>, Backend>(
      registry, "hygon.dtk.clover_local_memory", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "CloverLocalMemory"));
      });
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_clover_local_memory, register_clover_local_memory)
