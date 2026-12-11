// Ported from the Ascend Tril and Triu routes in InfiniOps 1ca4777 (MIT).
#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_tril.h"
#include "aclnnop/aclnn_triu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace infini::ops::ascend::aclnn {

template <bool Upper>
[[noreturn]] void triangular_fail_stop(const char *phase, std::int64_t status) {
  // Executor ownership or queued work can be uncertain after a CANN failure.
  std::fprintf(stderr, "Ascend %s %s failed (%lld)\n", Upper ? "Triu" : "Tril",
               phase, static_cast<long long>(status));
  std::abort();
}

template <bool Upper>
void submit_triangular(aclrtStream stream, const Tensor &input,
                       std::int64_t diagonal, const Tensor &out) {
  constexpr auto query = Upper ? aclnnTriuGetWorkspaceSize : aclnnTrilGetWorkspaceSize;
  constexpr auto query_inplace = [] {
    if constexpr (Upper)
      return &aclnnInplaceTriuGetWorkspaceSize;
    else
      return &aclnnInplaceTrilGetWorkspaceSize;
  }();
  constexpr auto execute = Upper ? aclnnTriu : aclnnTril;
  constexpr auto execute_inplace = Upper ? aclnnInplaceTriu : aclnnInplaceTril;
  auto *t_input = BuildAclTensor(input);
  auto *t_out = BuildAclTensor(out);
  if (!t_input || !t_out)
    triangular_fail_stop<Upper>("descriptor creation", -1);
  std::uint64_t workspace_size = 0;
  aclOpExecutor *executor = nullptr;
  const bool inplace = input.data() == out.data();
  auto status = inplace ? query_inplace(t_out, diagonal, &workspace_size, &executor)
                        : query(t_input, diagonal, t_out, &workspace_size, &executor);
  if (status != ACL_SUCCESS || !executor)
    triangular_fail_stop<Upper>("workspace query", status);
  void *workspace = nullptr;
  if (workspace_size) {
    status = aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (status != ACL_SUCCESS || !workspace)
      triangular_fail_stop<Upper>("workspace allocation", status);
  }
  status = inplace ? execute_inplace(workspace, workspace_size, executor, stream)
                   : execute(workspace, workspace_size, executor, stream);
  if (status != ACL_SUCCESS)
    triangular_fail_stop<Upper>("execution", status);
  // The non-repeatable executor retains descriptors and backing until completion.
  status = aclrtSynchronizeStream(stream);
  if (status != ACL_SUCCESS)
    triangular_fail_stop<Upper>("stream completion", status);
  if (workspace) {
    status = aclrtFree(workspace);
    if (status != ACL_SUCCESS)
      triangular_fail_stop<Upper>("workspace release", status);
  }
  status = aclDestroyTensor(t_input);
  if (status != ACL_SUCCESS)
    triangular_fail_stop<Upper>("input descriptor release", status);
  status = aclDestroyTensor(t_out);
  if (status != ACL_SUCCESS)
    triangular_fail_stop<Upper>("output descriptor release", status);
}

} // namespace infini::ops::ascend::aclnn
