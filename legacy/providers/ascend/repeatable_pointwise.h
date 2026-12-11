#pragma once

#include "../../../providers/ascend/aclnn/pointwise/execution.h"

namespace infini::ops::ascend {

template <class Submission>
class LegacyPointwiseExecutor {
public:
  template <class Rebind>
  void run(aclrtStream stream, const Submission &op,
           const typename Submission::Tensors &tensors, Rebind rebind) const {
    // Preserve the frozen unchecked ACLNN path and its repeatable executor.
    if (!executor_) {
      op.query(tensors, &bytes_, &executor_);
      aclSetAclOpExecutorRepeatable(executor_);
    } else {
      rebind(executor_);
    }
    aclnn::submit_pointwise<Submission>(stream, bytes_, executor_);
  }

private:
  mutable aclOpExecutor *executor_ = nullptr;
  mutable std::uint64_t bytes_ = 0;
};

} // namespace infini::ops::ascend
