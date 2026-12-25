#include <infini/ops/contracts/clover_block_conv1d.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/clover_block_conv1d/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_clover_block_conv1d final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_clover_block_conv1d::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::CloverBlockConv1dSubmission<Backend>, Backend>(
      registry, "hygon.dtk.clover_block_conv1d", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "CloverBlockConv1d"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_clover_block_conv1d)
