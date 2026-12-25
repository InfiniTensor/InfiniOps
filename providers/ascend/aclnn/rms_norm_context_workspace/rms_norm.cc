#include "context_plan.h"

namespace {
using namespace rms_workspace;
struct ascend_aclnn_rms_norm_context_workspace final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_rms_norm_context_workspace::publish(sdk::Registry &registry) {
  registry.add<Contract>({"ascend.aclnn.rms_norm.context_workspace.v1", Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      const auto dtype=args.input.dtype(), weight=args.weight.dtype();
      if (ctx.device.type()!=device || !ctx.stream || !args.input.numel() ||
          (dtype!=DataType::kFloat32 && dtype!=DataType::kFloat16 && dtype!=DataType::kBFloat16) ||
          (weight!=dtype && weight!=DataType::kFloat32))
        return Support::No("context-workspace RMSNorm requires nonempty matching or FP32-weight floating rows");
      return Support::Yes();
    },
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<Plan>(ctx,args,attrs);
    },device});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_rms_norm_context_workspace)
