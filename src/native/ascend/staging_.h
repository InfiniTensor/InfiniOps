#ifndef INFINI_OPS_ASCEND_STAGING__H_
#define INFINI_OPS_ASCEND_STAGING__H_

#include <cstddef>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_copy.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend {

// Copy `src` into `dst` on `stream` using an ACLNN copy executor. Both
// descriptors must have matching shapes and dtypes; strides may differ.
inline void CopyDeviceTensor(aclTensor* dst, const aclTensor* src,
                             aclrtStream stream, const char* slot) {
  aclOpExecutor* executor = nullptr;
  uint64_t workspace_size = 0;
  CheckAcl(
      aclnnInplaceCopyGetWorkspaceSize(dst, src, &workspace_size, &executor),
      "Ascend staging copy workspace query");
  auto& arena = GetWorkspacePool().Ensure(stream, workspace_size, slot);
  CheckAcl(aclnnInplaceCopy(arena.buf, workspace_size, executor, stream),
           "Ascend staging copy execution");
}

// Return a contiguous descriptor cache matching `tensor`'s shape and dtype.
inline AclTensorCache MakeContiguousCache(const Tensor& tensor) {
  std::vector<int64_t> shape(tensor.shape().begin(), tensor.shape().end());
  return AclTensorCache(std::move(shape), ToAclDtype(tensor.dtype()), nullptr);
}

// Stage `tensor` into the shared workspace pool and return its descriptor and
// data pointer. The source descriptor is bound to `source_cache`.
inline aclTensor* StageTensor(const Tensor& tensor,
                              AclTensorCache& source_cache,
                              AclTensorCache& staged_cache, const char* slot,
                              aclrtStream stream, void*& staged_data) {
  const auto bytes =
      static_cast<uint64_t>(tensor.numel()) * tensor.element_size();
  auto& arena = GetWorkspacePool().Ensure(stream, bytes, slot);
  staged_data = arena.buf;
  auto* dst = staged_cache.get(staged_data);
  auto* src = source_cache.get(const_cast<void*>(tensor.data()));
  CopyDeviceTensor(dst, src, stream, "ascend_stage_copy_ws");
  return dst;
}

}  // namespace infini::ops::ascend

#endif  // INFINI_OPS_ASCEND_STAGING__H_
