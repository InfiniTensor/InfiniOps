#pragma once

#include "workspace_pool.h"

namespace infini::ops::ascend {

using WorkspaceArena = aclnn::detail::WorkspaceArena;
using WorkspacePool = aclnn::detail::WorkspacePool<true>;

inline WorkspacePool &GetWorkspacePool() {
  static WorkspacePool pool;
  return pool;
}

} // namespace infini::ops::ascend
