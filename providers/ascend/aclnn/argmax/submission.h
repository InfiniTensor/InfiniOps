#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_argmax.h"
#include "aclnnop/aclnn_cast.h"

namespace infini::ops::ascend::aclnn {

// CANN requires FP32 promotion before reducing BF16 logits. Both interfaces
// use these descriptors and vendor entry points. The caller owns executors
// and the promotion buffer according to its preparation protocol.
struct ArgmaxSubmission {
  ArgmaxSubmission(const Tensor &input_view, const Tensor &out_view)
      : input(input_view), out(out_view),
        promote(input_view.dtype() == DataType::kBFloat16),
        bytes(promote ? input_view.numel() * sizeof(float) : 0) {}

  void prepare_promotion(std::int64_t count, void *address) {
    promoted = AclTensorCache({count}, ACL_FLOAT, address);
  }

  void prepare_promotion(const std::vector<std::int64_t> &shape, void *address) {
    promoted = AclTensorCache(shape, ACL_FLOAT, address);
  }

  static int query_cast(aclTensor *input, aclTensor *promoted,
                        std::uint64_t *bytes, aclOpExecutor **executor) {
    return aclnnCastGetWorkspaceSize(input, ACL_FLOAT, promoted, bytes, executor);
  }

  static int query_argmax(aclTensor *input, aclTensor *out,
                          std::uint64_t *bytes, aclOpExecutor **executor) {
    return aclnnArgMaxGetWorkspaceSize(input, 0, false, out, bytes, executor);
  }

  static int query_argmax(aclTensor *input, aclTensor *out, std::int64_t dim, bool keepdim,
                          std::uint64_t *bytes, aclOpExecutor **executor) {
    return aclnnArgMaxGetWorkspaceSize(input, dim, keepdim, out, bytes, executor);
  }

  mutable AclTensorCache input, out, promoted;
  bool promote;
  std::uint64_t bytes;
};

} // namespace infini::ops::ascend::aclnn
