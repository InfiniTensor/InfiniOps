#include <infini/ops/contracts/clover_mask_routes.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_mask_routes/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_clover_mask_routes final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_clover_mask_routes::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverMaskRoutesSubmission<Backend>, Backend>(
      registry, "hygon.dtk.clover_mask_routes", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "CloverMaskRoutes"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_clover_mask_routes)
