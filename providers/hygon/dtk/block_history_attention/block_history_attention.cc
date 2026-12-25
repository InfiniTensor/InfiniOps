#include <infini/ops/contracts/block_history_attention.h>
#include <infini/rt/hygon/runtime_.h>
#include "runtime.h"
#include "../common/reduced_caster.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/direct_plan.h"
#include "../../../common/cuda_style/block_history_attention/submission.h"

namespace {
using namespace infini::ops;
using Backend = Runtime<Device::Type::kHygon>;
struct hygon_dtk_block_history_attention final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_block_history_attention::publish(sdk::Registry &registry) {
  cuda_style::register_direct<cuda_style::BlockHistoryAttentionSubmission<Backend>, Backend>(
      registry, "hygon.dtk.block_history_attention", [](const Context &ctx) {
        return static_cast<bool>(hygon::qualify_current_device<Backend>(ctx, "BlockHistoryAttention"));
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_block_history_attention)
