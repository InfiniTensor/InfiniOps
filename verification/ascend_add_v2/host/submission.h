#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using aclrtContext = void *;
using aclrtStream = void *;
struct aclTensor { void *address = nullptr; };
struct aclOpExecutor {};
constexpr int ACL_SUCCESS = 0;
inline std::vector<std::string> trace;
inline std::vector<void *> queried, bound;
inline void *owner = (void *)1, *current = owner;
inline int device = 0;
inline bool alive = true;
inline std::string fail;
inline aclOpExecutor executor;
inline double observed_alpha = 0;

inline int call(const char *name) {
  trace.push_back(name);
  return fail == name ? 1 : 0;
}
inline int aclrtGetCurrentContext(void **p) {
  int result = call("context");
  *p = current;
  return result;
}
inline int aclrtGetDevice(int *p) {
  int result = call("device");
  *p = device;
  return result;
}
inline int aclrtSetCurrentContext(void *p) {
  int result = call("set_context");
  if (!result) current = p;
  return result;
}
inline int aclDestroyAclOpExecutor(aclOpExecutor *) { return call("destroy_executor"); }
inline int aclSetAclOpExecutorRepeatable(aclOpExecutor *) { return call("repeatable"); }
inline int aclSetInputTensorAddr(aclOpExecutor *, int i, aclTensor *, void *p) {
  bound.push_back(p);
  return call(i ? "bind_other" : "bind_input");
}
inline int aclSetOutputTensorAddr(aclOpExecutor *, int, aclTensor *, void *p) {
  bound.push_back(p);
  return call("bind_out");
}
inline bool IsAclRuntimeAlive() { return alive; }

namespace infini::ops::ascend::aclnn {
struct Tensor {
  void *p;
  void *data() const { return p; }
};
struct Context {
  struct Device { size_t index() const { return 0; } } device;
  void *stream;
};
inline void check(int result, const char *) {
  if (result) throw std::runtime_error("mock error");
}
struct Cache {
  aclTensor tensor;
  aclTensor *get(void *p) {
    trace.push_back(p ? "get_real" : "get_null");
    tensor.address = p;
    return fail == "get" ? nullptr : &tensor;
  }
  void destroy() { call("destroy_tensor"); }
  void release() { call("release_tensor"); }
};
inline aclTensor *bind(Cache &cache, const Tensor &tensor) { return cache.get(tensor.data()); }
struct NativeBackend { static bool runtime_alive() { call("native_alive"); return alive; } static void workspace() { call("native_pool"); } };
struct FrozenBackend { static bool runtime_alive() { call("frozen_alive"); return alive; } static void workspace() { call("frozen_pool"); } };
template<class Backend> struct AddSubmissionFor {
  mutable Cache input, other, out;
  double alpha;
  AddSubmissionFor(const Tensor &, const Tensor &, const Tensor &, double value) : alpha(value) { call("alpha"); }
  AddSubmissionFor(const AddSubmissionFor &) = delete;
  AddSubmissionFor &operator=(const AddSubmissionFor &) = delete;
  bool has_alpha() const { return fail != "alpha"; }
  void release_scalar(bool release) { call(release ? "destroy_scalar" : "release_scalar"); }
  int query(aclTensor *a, aclTensor *b, aclTensor *y, std::uint64_t *bytes, aclOpExecutor **out_executor) const {
    queried = {a->address, b->address, y->address};
    observed_alpha = alpha;
    int result = call("query");
    *bytes = 7;
    *out_executor = fail == "null_executor" ? nullptr : &executor;
    return result;
  }
  int submit(void *, std::uint64_t, aclOpExecutor *) const { Backend::workspace(); return call("submit"); }
};
}



