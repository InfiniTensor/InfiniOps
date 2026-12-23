#include <infini/ops/contracts/clover_live_mask.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_live_mask/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
void register_clover_live_mask(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverLiveMaskSubmission<Backend>, Backend>(
      registry, "hygon.dtk.clover_live_mask", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "CloverLiveMask"));
      });
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_clover_live_mask, register_clover_live_mask)
