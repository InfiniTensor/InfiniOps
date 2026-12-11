#pragma once

#include "submission.h"

namespace infini::ops::ascend::aclnn {

// Frozen slot 0 uses the same vendor operations and descriptors as the
// modern Plan. Keep its original unchecked, address-first executor policy.
class RepeatableGemmSubmission {
public:
  RepeatableGemmSubmission(const Tensor &a, const Tensor &b, const Tensor &out,
                           bool trans_a, bool trans_b, bool batched, float alpha)
      : submission_(a, b, out, trans_a, trans_b, batched, alpha) {}

  ~RepeatableGemmSubmission() {
    const bool runtime_alive = IsAclRuntimeAlive();
    submission_.release_descriptors(false);
    submission_.release_scalars(runtime_alive);
  }

  void run(aclrtStream stream, void *a, void *b, void *out) const {
    const auto tensors = submission_.bind(a, b, out);
    if (!executor_) {
      submission_.query(tensors, &bytes_, &executor_);
      aclSetAclOpExecutorRepeatable(executor_);
    } else {
      aclSetInputTensorAddr(executor_, 0, tensors.self, out);
      aclSetInputTensorAddr(executor_, 1, tensors.a, a);
      aclSetInputTensorAddr(executor_, 2, tensors.b, b);
      aclSetOutputTensorAddr(executor_, 0, tensors.out, out);
    }
    submission_.launch(stream, bytes_, executor_);
  }

private:
  GemmSubmission submission_;
  mutable aclOpExecutor *executor_ = nullptr;
  mutable std::uint64_t bytes_ = 0;
};

} // namespace infini::ops::ascend::aclnn
