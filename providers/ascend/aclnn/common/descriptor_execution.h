#pragma once

#include "status.h"
#include "descriptor_binding.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"

#include <cstdint>
#include <utility>

namespace infini::ops::ascend::aclnn {

namespace detail {
struct DescriptorExecutorState {
  aclOpExecutor *executor = nullptr;
  std::uint64_t bytes = 0;
};
template <bool Repeatable> struct DescriptorExecutionState {};
template <> struct DescriptorExecutionState<true> {
  mutable DescriptorExecutorState state;
};
} // namespace detail

// Complete provider-owned execution for descriptor-based ACLNN operations.
// Ordinary typed providers retain checked one-shot queries. The frozen legacy
// policy retains address-first preparation and unchecked executor reuse.
template <class Submission, bool Repeatable>
class DescriptorExecution : private detail::DescriptorExecutionState<Repeatable> {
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
    const auto tensors = submission_.template bind_views<!Repeatable>(views...);
    if constexpr (Repeatable) {
      run_with_state(this->state, stream, tensors, views...);
    } else {
      detail::DescriptorExecutorState transient;
      run_with_state(transient, stream, tensors, views...);
    }
  }

private:
  template <class Tensors, class... Views>
  void run_with_state(detail::DescriptorExecutorState &state, aclrtStream stream,
                       const Tensors &tensors, const Views &...views) const {
    if (Repeatable && state.executor) {
      submission_.rebind(state.executor, tensors, views...);
    } else {
      [[maybe_unused]] const auto status = submission_.query(tensors, &state.bytes, &state.executor);
      if constexpr (Repeatable) {
        aclSetAclOpExecutorRepeatable(state.executor);
      } else {
        check(status, Submission::query_name);
        if (!state.executor)
          throw std::runtime_error(Submission::missing_executor);
      }
    }
    auto &workspace = Submission::workspace(stream, state.bytes);
    [[maybe_unused]] const auto status = Submission::execute(workspace.buf, state.bytes, state.executor, stream);
    if constexpr (!Repeatable)
      check(status, Submission::execute_name);
  }

  Submission submission_;
};

} // namespace infini::ops::ascend::aclnn
