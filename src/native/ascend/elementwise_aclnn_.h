#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend::elementwise {

struct View {
  aclTensor* ptr;
  explicit View(const Tensor& x) : ptr(BuildAclTensor(x)) {}
  explicit View(const std::optional<Tensor>& x)
      : ptr(x ? BuildAclTensor(*x) : nullptr) {}
  View(const View&) = delete;
  View& operator=(const View&) = delete;
  ~View() {
    if (ptr) aclDestroyTensor(ptr);
  }
  operator aclTensor*() const { return ptr; }
};

struct Scalar {
  double storage;
  aclScalar* ptr;
  explicit Scalar(std::optional<double> value)
      : storage(value.value_or(0.0)),
        ptr(value ? aclCreateScalar(&storage, ACL_DOUBLE) : nullptr) {}
  Scalar(const Scalar&) = delete;
  Scalar& operator=(const Scalar&) = delete;
  ~Scalar() {
    if (ptr) aclDestroyScalar(ptr);
  }
  operator aclScalar*() const { return ptr; }
};

template <class Prepare, class Launch, class... Args>
inline void Run(aclrtStream stream, const char* name, Prepare prepare,
                Launch launch, const Args&... args) {
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  auto status = prepare(args..., &size, &executor);
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(name) + " prepare failed " +
                             std::to_string(status));
  auto& arena = GetWorkspacePool().Ensure(stream, size, "workspace");
  status = launch(arena.buf, size, executor, stream);
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(name) + " execution failed " +
                             std::to_string(status));
}

}  // namespace infini::ops::ascend::elementwise
