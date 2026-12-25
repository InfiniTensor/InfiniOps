#include "context_plan.h"

namespace {
using namespace fused_workspace;
struct ascend_aclnn_fused_add_rms_norm_context_workspace final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_fused_add_rms_norm_context_workspace::publish(sdk::Registry &registry) {
  registry.add<Contract>({"ascend.aclnn.fused_add_rms_norm.context_workspace.v1", Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      if (ctx.device.type() != device || !ctx.stream || !args.input.numel() ||
          (args.input.ndim() != 2 && args.input.ndim() != 3) || args.input.dtype() != DataType::kBFloat16 ||
          !args.weight || !args.input.IsContiguous() || !args.residual.IsContiguous() || !args.weight->IsContiguous())
        return Support::No("context-workspace FusedRMS requires nonempty contiguous BF16 rank2/3 with weight and explicit stream");
      return Support::Yes();
    },
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<Plan>(ctx, args, attrs);
    }, device});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_fused_add_rms_norm_context_workspace)
