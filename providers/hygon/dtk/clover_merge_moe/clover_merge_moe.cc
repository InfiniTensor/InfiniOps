#include <infini/ops/contracts/clover_merge_moe.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_merge_moe/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
void register_clover_merge_moe(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverMergeMoeSubmission<Backend>, Backend>(
      registry, "hygon.dtk.clover_merge_moe", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "CloverMergeMoe"));
      });
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_clover_merge_moe, register_clover_merge_moe)
