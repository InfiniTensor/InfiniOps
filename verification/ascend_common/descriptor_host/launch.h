#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
using aclrtStream = void *;
using aclDataType = int;
struct aclTensor { void *address; };
struct aclOpExecutor {};
struct aclTensorList {}; inline aclTensorList tensor_list;

inline aclOpExecutor executor;
inline std::vector<std::string> events;
inline std::vector<void *> addresses;
inline std::string failure;
inline bool alive = true;
inline int attribute = -1;
inline void record(const std::string &s) { events.push_back(s); }
inline int result(const char *name) { record(name); return failure == name; }
inline aclTensorList *aclCreateTensorList(const aclTensor *const *, std::uint64_t) { record("list"); return failure == "list" ? nullptr : &tensor_list; }
inline int aclDestroyTensorList(aclTensorList *) { return result("destroy_list"); }
inline int aclSetAclOpExecutorRepeatable(aclOpExecutor *) { return result("repeatable"); }
inline int aclSetRawTensorAddr(aclTensor *tensor, void *p) {
  if (result("raw")) return 1;
  tensor->address = p;
  return 0;
}
inline int aclSetInputTensorAddr(aclOpExecutor *, int index, aclTensor *, void *p) {
  addresses.push_back(p); return result(index ? "input1" : "input0");
}
inline int aclSetOutputTensorAddr(aclOpExecutor *, int, aclTensor *, void *p) {
  addresses.push_back(p); return result("output0");
}
inline bool IsAclRuntimeAlive() { return alive; }
namespace infini::ops::ascend::aclnn {
struct Tensor { void *ptr; int type; void *data() const { return ptr; } int dtype() const { return type; } };
using DataType = int;
inline bool IsIntegerDtype(DataType) { return false; }
inline int ToAclDtype(int type) { return type; }
struct AclTensorCache {
  explicit AclTensorCache(const Tensor &) {}
  aclTensor tensor{};
  ~AclTensorCache() { if (tensor.address && alive) record("destroy"); }
  aclTensor *get(void *p) {
    record("get");
    int index = 0;
    for (const auto &s : events) if (s=="get") ++index;
    if (failure=="bind_checked" || failure=="bind"+std::to_string(index)) return nullptr;
    tensor.address = p;
    return &tensor;
  }
  void release() { record("release"); tensor.address=nullptr; }
};
inline aclTensor *bind(AclTensorCache &cache, const Tensor &view) {
  record("bind_checked");
  if (failure == "bind_checked") throw std::runtime_error("bind failure");
  return cache.get(view.data());
}

struct Workspace { void *buf = nullptr; };
struct Pool {
  Workspace workspace;
  Workspace &Ensure(aclrtStream, std::uint64_t) { record("ensure"); return workspace; }
  Workspace &Ensure(aclrtStream, std::uint64_t, const char *) { record("ensure_slot"); return workspace; }
};
inline Pool &GetWorkspacePool() { static Pool pool; return pool; }
struct FrozenCache : AclTensorCache { using AclTensorCache::AclTensorCache; aclTensor *get(void *p) { record("frozen_cache"); return AclTensorCache::get(p); } };
struct FrozenBackend { using TensorCache = FrozenCache; static bool runtime_alive() { record("frozen_alive"); return alive; } static Workspace &workspace(aclrtStream s, std::uint64_t b) { record("frozen_pool"); return GetWorkspacePool().Ensure(s,b); } static Workspace &workspace(aclrtStream s, std::uint64_t b, const char *slot) { record("frozen_pool_slot"); return GetWorkspacePool().Ensure(s,b,slot); } };
}



