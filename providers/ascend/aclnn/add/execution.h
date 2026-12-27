#pragma once

#include "submission.h"
#include "../common/descriptor_binding.h"

namespace infini::ops::ascend::aclnn {
namespace detail {

template <bool Checked> struct AddExecutionContext {
  explicit AddExecutionContext(const Context *) noexcept {}
  const char *binding_error(aclrtStream) const noexcept { return nullptr; }
};

template <> struct AddExecutionContext<true> {
  explicit AddExecutionContext(const Context *context) {
    if (!context)
      throw std::invalid_argument("Ascend Add requires a prepared execution context");
    std::int32_t ordinal = -1;
    check(aclrtGetCurrentContext(&owner), "read Add's CANN context");
    check(aclrtGetDevice(&ordinal), "read Add's active device");
    if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != context->device.index())
      throw std::invalid_argument("Ascend Add requires the owning CANN context on the prepared device");
    stream = static_cast<aclrtStream>(context->stream);
  }

  const char *binding_error(aclrtStream current_stream) const {
    if (current_stream != stream)
      return "Ascend Add plan requires its original stream";
    aclrtContext current = nullptr;
    if (aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner)
      return "Ascend Add plan requires its owning CANN context";
    return nullptr;
  }

  aclrtContext owner = nullptr;
  aclrtStream stream = nullptr;
};
} // namespace detail

// One provider-owned prepare/rebind/submit engine. The frozen legacy protocol
// differs from the checked typed protocol in first-query addresses, error
// handling and cleanup; these are compile-time choices, not a second executor.
template <bool Checked, class Backend = NativeBackend>
class AddExecution : private detail::AddExecutionContext<Checked> {
  using Binding = detail::AddExecutionContext<Checked>;

public:
  AddExecution(const Tensor &input, const Tensor &other, const Tensor &out,
               double alpha, const Context *context = nullptr)
      : Binding(context), submission_(input, other, out, alpha) {
    if constexpr (Checked) {
      if (!submission_.has_alpha())
        throw std::runtime_error("Ascend Add could not create its alpha scalar");
    }
  }

  AddExecution(const AddExecution &) = delete;
  AddExecution &operator=(const AddExecution &) = delete;
  AddExecution(AddExecution &&) = delete;
  AddExecution &operator=(AddExecution &&) = delete;

  ~AddExecution() {
    if constexpr (Checked) {
      aclrtContext caller = nullptr;
      const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                            (caller == this->owner || aclrtSetCurrentContext(this->owner) == ACL_SUCCESS);
      const bool can_release = in_owner &&
                               (!executor_ || aclDestroyAclOpExecutor(executor_) == ACL_SUCCESS);
      if (can_release) {
        submission_.input.destroy();
        submission_.other.destroy();
        submission_.out.destroy();
      } else {
        release_descriptors();
      }
      submission_.release_scalar(can_release);
      if (in_owner && caller != this->owner)
        aclrtSetCurrentContext(caller);
    } else {
      const bool runtime_alive = Backend::runtime_alive();
      if (runtime_alive)
        release_descriptors();
      submission_.release_scalar(runtime_alive);
    }
  }

  using Binding::binding_error;

  void run(aclrtStream stream, const Tensor &input, const Tensor &other,
           const Tensor &out) const {
    run_with_submission(stream, [this, stream](std::uint64_t bytes, aclOpExecutor *executor) {
      return submission_.submit(stream, bytes, executor);
    }, input, other, out);
  }

  template <class Workspace>
  void run_with_workspace(aclrtStream stream, Workspace workspace, const Tensor &input,
                          const Tensor &other, const Tensor &out) const {
    run_with_submission(stream, [this, stream, workspace](std::uint64_t bytes, aclOpExecutor *executor) {
      return submission_.submit_with_workspace(stream, workspace(bytes), bytes, executor);
    }, input, other, out);
  }

private:
  template <class Submit>
  void run_with_submission(aclrtStream stream, Submit submit, const Tensor &input,
                           const Tensor &other, const Tensor &out) const {
    if (const auto *error = binding_error(stream))
      throw std::invalid_argument(error);
    const bool first = !executor_;
    aclTensor *a = nullptr, *b = nullptr, *y = nullptr;
    if constexpr (!Checked) {
      a = submission_.input.get(const_cast<void *>(input.data()));
      b = submission_.other.get(const_cast<void *>(other.data()));
      y = submission_.out.get(const_cast<void *>(out.data()));
    }
    if (first) {
      if constexpr (Checked) {
        a = submission_.input.get(nullptr);
        b = submission_.other.get(nullptr);
        y = submission_.out.get(nullptr);
        if (!a || !b || !y)
          throw std::runtime_error("Ascend Add could not create its tensor descriptors");
      }
      // Preserve checked publication only after repeatable setup succeeds;
      // the frozen unchecked path queries directly into its retained pointer.
      aclOpExecutor *uncommitted = nullptr;
      auto **destination = &executor_;
      if constexpr (Checked)
        destination = &uncommitted;
      [[maybe_unused]] const auto status = submission_.query(a, b, y, &bytes_, destination);
      if constexpr (Checked) {
        check(status, "aclnnAddGetWorkspaceSize");
        if (!*destination)
          throw std::runtime_error("Ascend Add returned no executor");
      }
      [[maybe_unused]] const auto repeatable = aclSetAclOpExecutorRepeatable(*destination);
      if constexpr (Checked) {
        check(repeatable, "enable ACLNN Add executor reuse");
        executor_ = uncommitted;
      }
    }
    if (Checked || !first) {
      if constexpr (Checked) {
        // The typed protocol also binds real addresses on its first execution.
        a = bind_descriptor<true>(submission_.input, input);
        check(aclSetInputTensorAddr(executor_, 0, a, const_cast<void *>(input.data())), "bind Add input");
        b = bind_descriptor<true>(submission_.other, other);
        check(aclSetInputTensorAddr(executor_, 1, b, const_cast<void *>(other.data())), "bind Add other");
        y = bind_descriptor<true>(submission_.out, out);
        check(aclSetOutputTensorAddr(executor_, 0, y, const_cast<void *>(out.data())), "bind Add output");
      } else {
        aclSetInputTensorAddr(executor_, 0, a, const_cast<void *>(input.data()));
        aclSetInputTensorAddr(executor_, 1, b, const_cast<void *>(other.data()));
        aclSetOutputTensorAddr(executor_, 0, y, const_cast<void *>(out.data()));
      }
    }
    [[maybe_unused]] const auto status = submit(bytes_, executor_);
    if constexpr (Checked)
      check(status, "aclnnAdd");
  }

private:
  void release_descriptors() noexcept {
    submission_.input.release();
    submission_.other.release();
    submission_.out.release();
  }

  AddSubmissionFor<Backend> submission_;
  mutable aclOpExecutor *executor_ = nullptr;
  mutable std::uint64_t bytes_ = 0;
};

} // namespace infini::ops::ascend::aclnn
