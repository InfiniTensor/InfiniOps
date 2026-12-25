#include <infini/ops/contracts/masked_update_rows.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/masked_update_rows/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_masked_update_rows final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_masked_update_rows::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::MaskedUpdateRowsSubmission<Backend>, Backend>(
      registry, "hygon.dtk.masked_update_rows", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "MaskedUpdateRows"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_masked_update_rows)
