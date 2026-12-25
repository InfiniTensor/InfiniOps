#include <infini/ops/contracts/block_depthwise_conv1d_silu.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/block_depthwise_conv1d_silu/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_block_depthwise_conv1d_silu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_block_depthwise_conv1d_silu::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::BlockDepthwiseConv1dSiluSubmission<Backend>, Backend>(
      registry, "hygon.dtk.block_depthwise_conv1d_silu", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "BlockDepthwiseConv1dSilu"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_block_depthwise_conv1d_silu)
