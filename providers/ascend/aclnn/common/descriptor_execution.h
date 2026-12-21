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
template <class Submission, bool Repeatable> struct DescriptorExecutionState {};
template <class Submission> struct DescriptorExecutionState<Submission, true> {
  mutable DescriptorExecutorState state;
  mutable typename Submission::Tensors tensors{};
  mutable bool failed = false;
};

inline void rebind_input(aclOpExecutor *executor, std::size_t index, aclTensor *tensor, void *address) {
  check(aclSetRawTensorAddr(tensor, address), "aclSetRawTensorAddr");
  check(aclSetInputTensorAddr(executor, index, tensor, address), "aclSetInputTensorAddr");
}

inline void rebind_output(aclOpExecutor *executor, std::size_t index, aclTensor *tensor, void *address) {
  check(aclSetRawTensorAddr(tensor, address), "aclSetRawTensorAddr");
  check(aclSetOutputTensorAddr(executor, index, tensor, address), "aclSetOutputTensorAddr");
}
} // namespace detail

// Reuse controls descriptor lifetime only. Every vendor status must succeed.
template <class Submission, bool Repeatable>
class DescriptorExecution : private detail::DescriptorExecutionState<Submission, Repeatable> {
public:
  template <class... Args>
  explicit DescriptorExecution(Args &&...args) : submission_(std::forward<Args>(args)...) {}

  DescriptorExecution(const DescriptorExecution &) = delete;
  DescriptorExecution &operator=(const DescriptorExecution &) = delete;

  ~DescriptorExecution() {
    if constexpr (Repeatable) {
      if (Submission::runtime_alive())
        submission_.release_descriptors();
    }
  }

  // Disarm destruction when the owner can no longer make its CANN context current.
  void detach_descriptors() noexcept { submission_.release_descriptors(); }

  template <class... Views>
  void run(aclrtStream stream, const Views &...views) const {
    if constexpr (Repeatable) {
      if (this->failed)
        throw std::runtime_error("Ascend ACLNN execution failed previously. Prepare a new plan.");
      // A partial rebind or a failed submission leaves vendor state unspecified.
      // Publish only a fully prepared executor and never retry a failed plan.
      this->failed = true;
      if (!this->state.executor) {
        this->tensors = submission_.template bind_views<true>(views...);
        this->state = prepare(this->tensors);
      } else {
        submission_.rebind(this->state.executor, this->tensors, views...);
      }
      execute(stream, this->state);
      this->failed = false;
    } else {
      execute(stream, prepare(submission_.template bind_views<true>(views...)));
    }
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

  static void execute(aclrtStream stream, const detail::DescriptorExecutorState &state) {
    auto &workspace = Submission::workspace(stream, state.bytes);
    check(Submission::execute(workspace.buf, state.bytes, state.executor, stream), Submission::execute_name);
  }

  Submission submission_;
};

} // namespace infini::ops::ascend::aclnn
