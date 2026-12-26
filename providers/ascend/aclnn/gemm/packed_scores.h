#pragma once

#include "submission.h"
#include <aclnnop/aclnn_batch_matmul.h>
#include <infini/ops/contracts/gemm.h>

namespace infini::ops::ascend::aclnn {

// On the qualified CANN 9.1 bundle, Baddbmm scales even a unit-alpha
// product in place. Keep the packed layout, operand order and KEEP_DTYPE
// policy, but omit that extra read/write of the entire score matrix.
class PackedScores final : public GemmSubmission {
public:
  using GemmSubmission::GemmSubmission;

  // Called only after the provider's FullFp32 capability checks.
  static bool matches(const contracts::Gemm::Args &args, const contracts::Gemm::Attrs &attrs) {
    if (!attrs.full_fp32 || args.y.ndim() != 3 || attrs.alpha.value_or(1.f) != 1.f)
      return false;
    const auto heads = args.y.size(0);
    return (heads == 8 || heads == 16) && args.y.size(1) == 4096 && args.y.size(2) == 4096 &&
           args.a.size(2) == 72;
  }

  int query(Tensors tensors, std::uint64_t *bytes, aclOpExecutor **executor) const {
    return aclnnBatchMatMulGetWorkspaceSize(tensors.a, tensors.b, tensors.out, 0, bytes, executor);
  }

  int launch(aclrtStream stream, std::uint64_t bytes, aclOpExecutor *executor) const {
    auto &workspace = GetWorkspacePool().Ensure(stream, bytes);
    return aclnnBatchMatMul(workspace.buf, bytes, executor, stream);
  }
};

} // namespace infini::ops::ascend::aclnn
