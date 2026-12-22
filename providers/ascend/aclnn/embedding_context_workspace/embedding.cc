#include "context_plan.h"
namespace {
using namespace embedding_workspace;
void register_provider(sdk::Registry &registry) {
  registry.add<Contract>({"ascend.aclnn.embedding.context_workspace.v1", Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      if (ctx.device.type() != device || !ctx.stream || attrs.max_norm || !args.input.numel() ||
          (args.input.dtype() != DataType::kInt32 && args.input.dtype() != DataType::kInt64) ||
          !args.input.IsContiguous() || !args.weight.IsContiguous() || !args.out.IsContiguous())
        return Support::No("context-workspace Embedding requires nonempty contiguous gather with signed indices and explicit stream");
      return Support::Yes();
    },
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(ctx, args);
    }, device});
}
}
INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_embedding_context_workspace, register_provider)
