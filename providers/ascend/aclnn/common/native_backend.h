#pragma once

#include "launch.h"

namespace infini::ops::ascend::aclnn {
struct NativeBackend {
  using TensorCache = AclTensorCache;
  static bool is_integer(DataType type) { return IsIntegerDtype(type); }
  static aclDataType acl_dtype(DataType type) { return ToAclDtype(type); }
  static bool runtime_alive() { return IsAclRuntimeAlive(); }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes) {
    return GetWorkspacePool().Ensure(stream, bytes);
  }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes, const char *slot) {
    return GetWorkspacePool().Ensure(stream, bytes, slot);
  }
};
} // namespace infini::ops::ascend::aclnn
