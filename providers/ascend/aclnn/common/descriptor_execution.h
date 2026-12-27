#pragma once

#include "status.h"
#include "descriptor_binding.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace infini::ops::ascend::aclnn {

namespace detail {
struct DescriptorExecutorState {
  aclOpExecutor *executor = nullptr;
  std::uint64_t bytes = 0;
};
inline void rebind_input(aclOpExecutor *executor, std::size_t index, aclTensor *tensor, void *address) {
  check(aclSetRawTensorAddr(tensor, address), "aclSetRawTensorAddr");
  if (executor)
    check(aclSetInputTensorAddr(executor, index, tensor, address), "aclSetInputTensorAddr");
}

inline void rebind_output(aclOpExecutor *executor, std::size_t index, aclTensor *tensor, void *address) {
  check(aclSetRawTensorAddr(tensor, address), "aclSetRawTensorAddr");
  if (executor)
    check(aclSetOutputTensorAddr(executor, index, tensor, address), "aclSetOutputTensorAddr");
}
} // namespace detail

// Reuse controls descriptor lifetime only. Every vendor status must succeed.
template <class Submission, bool Repeatable>
class DescriptorExecution {
public:
  template <class... Args>
  explicit DescriptorExecution(Args &&...args) : submission_(std::forward<Args>(args)...) {}

  DescriptorExecution(const DescriptorExecution &) = delete;
  DescriptorExecution &operator=(const DescriptorExecution &) = delete;

  ~DescriptorExecution() {
    if constexpr (Repeatable) {
      if (bound_ && Submission::runtime_alive())
        submission_.release_descriptors();
    }
  }

  // Disarm destruction when the owner can no longer make its CANN context current.
  void detach_descriptors() noexcept { submission_.release_descriptors(); }

  template <class... Views>
  void run(aclrtStream stream, const Views &...views) const {
    run_with_workspace(stream, [stream](std::uint64_t bytes) {
      return Submission::workspace(stream, bytes).buf;
    }, views...);
  }

  template <class Workspace, class... Views>
  void run_with_workspace(aclrtStream stream, Workspace workspace, const Views &...views) const {
    if (failed_)
      throw std::runtime_error("Ascend ACLNN execution failed previously. Prepare a new plan.");
    // A partial bind must not go back through the unchecked fixed tensor cache.
    // Only detach descriptors once all of them have been passed to a query.
    failed_ = true;
    if (!bound_) {
      tensors_ = submission_.template bind_views<true>(views...);
      bound_ = true;
      if constexpr (Repeatable)
        state_ = prepare(tensors_);
    } else {
      // One-shot executors still reuse descriptors. Update raw addresses only
      // in that case, then obtain a fresh executor for this submission.
      submission_.rebind(state_.executor, tensors_, views...);
    }
    if constexpr (Repeatable)
      execute(stream, workspace, state_);
    else
      execute(stream, workspace, prepare(tensors_));
    failed_ = false;
  }

private:
  detail::DescriptorExecutorState prepare(const typename Submission::Tensors &tensors) const {
    detail::DescriptorExecutorState pending;
    check(submission_.query(tensors, &pending.bytes, &pending.executor), Submission::query_name);
    if (!pending.executor)
      throw std::runtime_error(Submission::missing_executor);
    if constexpr (Repeatable)
      check(aclSetAclOpExecutorRepeatable(pending.executor), "aclSetAclOpExecutorRepeatable");
    return pending;
  }

  template <class Workspace>
  static void execute(aclrtStream stream, Workspace workspace, const detail::DescriptorExecutorState &state) {
    check(Submission::execute(workspace(state.bytes), state.bytes, state.executor, stream), Submission::execute_name);
  }

  Submission submission_;
  mutable typename Submission::Tensors tensors_{};
  mutable detail::DescriptorExecutorState state_;
  mutable bool bound_ = false;
  mutable bool failed_ = false;
};

} // namespace infini::ops::ascend::aclnn
