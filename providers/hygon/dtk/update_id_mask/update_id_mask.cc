#include <infini/ops/contracts/update_id_mask.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/update_id_mask/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_update_id_mask final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_update_id_mask::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::UpdateIdMaskSubmission<Backend>, Backend>(
      registry, "hygon.dtk.update_id_mask", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "UpdateIdMask"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_update_id_mask)
