#pragma once

#include <infini/ops/runtime.h>

#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "status.h"

#include <stdexcept>
#include <string>

namespace infini::ops::ascend::aclnn {

// One slot per independent temporary. Prepared plans reuse the high-water
// allocation on their bound stream. Borrowed calls retain the native pool's
// capture and retirement policy. Never bypass a managed client's quota.
class EagerWorkspace {
  PlanScratch scratch_;

public:
  // Shared lowerings also serve stream-only callers with a native pool.
  void *get(const Context *ctx, aclrtStream stream, std::uint64_t bytes,
            const char *slot = "workspace") {
    if (!ctx) return GetWorkspacePool().Ensure(stream, bytes, slot).buf;
    if (stream != ctx->stream) throw std::invalid_argument("ACLNN workspace stream mismatch");
    return get(*ctx, bytes, slot);
  }

  auto on(const Context &ctx) {
    return [this, &ctx](std::uint64_t bytes) { return get(ctx, bytes); };
  }

  void *get(const Context &ctx, std::uint64_t bytes, const char *slot = "workspace") {
    if (!bytes) return nullptr;
    if (scratch_.bind(ctx, bytes, 32)) return scratch_.data();
    return GetWorkspacePool().Ensure(static_cast<aclrtStream>(ctx.stream), bytes, slot).buf;
  }
};

inline aclTensor *bind(AclTensorCache &descriptor, const Tensor &view) {
  auto *tensor = descriptor.get(const_cast<void *>(view.data()));
  if (!tensor)
    throw std::runtime_error("Ascend ACLNN could not bind a tensor descriptor");
  return tensor;
}

} // namespace infini::ops::ascend::aclnn
