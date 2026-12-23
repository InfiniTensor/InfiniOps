// Ported from the Ascend Tril and Triu routes in InfiniOps 1ca4777 (MIT).
#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_tril.h"
#include "aclnnop/aclnn_triu.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::ascend::aclnn {

template <bool Upper>
void submit_triangular(aclrtStream stream, const Tensor &input,
                       std::int64_t diagonal, const Tensor &out, bool &poisoned) {
  if (poisoned)
    throw std::runtime_error("Ascend triangular plan cannot be reused after a drain failure");
  constexpr auto query = Upper ? aclnnTriuGetWorkspaceSize : aclnnTrilGetWorkspaceSize;
  constexpr auto query_inplace = [] {
    if constexpr (Upper)
      return &aclnnInplaceTriuGetWorkspaceSize;
    else
      return &aclnnInplaceTrilGetWorkspaceSize;
  }();
  constexpr auto execute = Upper ? aclnnTriu : aclnnTril;
  constexpr auto execute_inplace = Upper ? aclnnInplaceTriu : aclnnInplaceTril;
  using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
  Descriptor src(BuildAclTensor(input), aclDestroyTensor);
  Descriptor dst(BuildAclTensor(out), aclDestroyTensor);
  if (!src || !dst)
    throw std::runtime_error("Ascend triangular descriptor creation failed");
  const bool inplace = input.data() == out.data();
  std::uint64_t bytes = 0;
  aclOpExecutor *raw = nullptr;
  const auto query_status = inplace ? query_inplace(dst.get(), diagonal, &bytes, &raw)
                                    : query(src.get(), diagonal, dst.get(), &bytes, &raw);
  std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)>
      executor(raw, aclDestroyAclOpExecutor);
  check(query_status, "Ascend triangular workspace query");
  if (!executor)
    throw std::runtime_error("Ascend triangular query returned no executor");
  std::unique_ptr<void, decltype(&aclrtFree)> workspace(nullptr, aclrtFree);
  if (bytes) {
    void *ptr = nullptr;
    const auto status = aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    workspace.reset(ptr);
    check(status, "Ascend triangular workspace allocation");
    if (!ptr) throw std::bad_alloc();
  }
  // Non-repeatable executors transfer to CANN at submission. Never retry
  // or free their descriptors until the owning stream has drained.
  const auto submitted = inplace ? execute_inplace(workspace.get(), bytes, executor.release(), stream)
                                 : execute(workspace.get(), bytes, executor.release(), stream);
  const auto drained = aclrtSynchronizeStream(stream);
  if (drained != ACL_SUCCESS) {
    poisoned = true;
    // A second barrier is only permitted during error recovery.
    if (aclrtSynchronizeDevice() == ACL_SUCCESS)
      check(drained, "Ascend triangular stream completion");
    // No completion proof: leave backing to context teardown, never recycle it.
    src.release();
    dst.release();
    workspace.release();
    check(drained, "Ascend triangular could not drain stream, retire context");
  }
  check(submitted, "Ascend triangular execution");
  if (workspace)
    check(aclrtFree(workspace.release()), "Ascend triangular workspace release");
  check(aclDestroyTensor(src.release()), "Ascend triangular input descriptor release");
  check(aclDestroyTensor(dst.release()), "Ascend triangular output descriptor release");
}

} // namespace infini::ops::ascend::aclnn
