#ifndef INFINI_OPS_ASCEND_STRIDED_COPY_H_
#define INFINI_OPS_ASCEND_STRIDED_COPY_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "common/contract.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend {

// The prepared operator owns the descriptors. CANN consumes the InplaceCopy
// executor, so obtain a new executor on each launch.
inline void CopyStrided(aclTensor* out, aclTensor* input, aclrtStream stream) {
  if (!input || !out) INFINI_OPS_INVALID("Copy tensor creation failed");
  aclOpExecutor* executor = nullptr;
  uint64_t workspace_size = 0;
  if (aclnnInplaceCopyGetWorkspaceSize(out, input, &workspace_size,
                                       &executor) != ACL_SUCCESS ||
      !executor) {
    INFINI_OPS_INVALID("Copy workspace query failed");
  }
  auto& arena = GetWorkspacePool().Ensure(stream, workspace_size);
  if (aclnnInplaceCopy(arena.buf, workspace_size, executor, stream) !=
      ACL_SUCCESS) {
    INFINI_OPS_INVALID("Copy execution failed");
  }
}

}  // namespace infini::ops::ascend

#endif  // INFINI_OPS_ASCEND_STRIDED_COPY_H_
