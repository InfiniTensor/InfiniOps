#pragma once

#include "../workspace_pool.h"

namespace infini::ops::frozen_ascend {

using WorkspaceArena = ascend::aclnn::detail::WorkspaceArena;
using WorkspacePool = ascend::aclnn::detail::WorkspacePool<false>;

inline WorkspacePool &GetWorkspacePool() {
  static WorkspacePool pool;
  return pool;
}

} // namespace infini::ops::frozen_ascend
