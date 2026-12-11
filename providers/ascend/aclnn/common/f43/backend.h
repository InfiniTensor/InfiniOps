#pragma once

#include "common.h"
#include "workspace_pool_.h"

namespace infini::ops::ascend::aclnn {
// Keep the fixed Tensor SDK descriptor geometry and its own shared pool.
// This contains no registration, selector or dependency on legacy headers.
struct FrozenTensorBackend {
  using TensorCache = frozen_ascend::AclTensorCache;
  static bool is_integer(DataType type) { return frozen_ascend::IsIntegerDtype(type); }
  static aclDataType acl_dtype(DataType type) { return frozen_ascend::ToAclDtype(type); }
  static bool runtime_alive() { return frozen_ascend::IsAclRuntimeAlive(); }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes) {
    return frozen_ascend::GetWorkspacePool().Ensure(stream, bytes);
  }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes, const char *slot) {
    return frozen_ascend::GetWorkspacePool().Ensure(stream, bytes, slot);
  }
};
} // namespace infini::ops::ascend::aclnn
