#pragma once

#include "../common/launch.h"
#include "../common/descriptor_binding.h"
#include "aclnnop/aclnn_copy.h"

#include <cstdint>

namespace infini::ops::ascend::aclnn {

struct CopySubmission {
  CopySubmission(const Tensor &input, const Tensor &out)
      : input(broadcast_view(input, out)), out(out) {}

  static int query(aclTensor *input, aclTensor *out, std::uint64_t *bytes,
                   aclOpExecutor **executor) {
    return aclnnInplaceCopyGetWorkspaceSize(out, input, bytes, executor);
  }

  static int submit(aclrtStream stream, std::uint64_t bytes, aclOpExecutor *executor) {
    auto &workspace = GetWorkspacePool().Ensure(stream, bytes);
    return aclnnInplaceCopy(workspace.buf, bytes, executor, stream);
  }

  mutable AclTensorCache input, out;

private:
  static Tensor broadcast_view(const Tensor &input, const Tensor &out) {
    Tensor::Strides strides(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (Tensor::Size axis = 0; axis < input.ndim(); ++axis)
      strides[leading + axis] = input.size(axis) == 1 ? 0 : input.stride(axis);
    return Tensor{const_cast<void *>(input.data()), out.shape(), input.dtype(),
                  input.device(), strides};
  }
};

// Copy consumes its executor on submission, including when marked repeatable.
// Keep query, workspace and submission in the provider for both public fronts.
// Checked controls the frozen error/no-op policy, never executor reuse.
template <bool Checked> class CopyExecution {
public:
  CopyExecution(const Tensor &input, const Tensor &out) : submission_(input, out) {}

  void run(aclrtStream stream, const Tensor &input, const Tensor &out) const {
    if constexpr (Checked) {
      if (!out.numel() ||
          (input.data() == out.data() && input.shape() == out.shape() &&
           input.strides() == out.strides()))
        return;
    }
    auto *source = bind_descriptor<Checked>(submission_.input, input);
    auto *destination = bind_descriptor<Checked>(submission_.out, out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    [[maybe_unused]] const auto query_status =
        submission_.query(source, destination, &bytes, &executor);
    if constexpr (Checked) {
      check(query_status, "aclnnInplaceCopyGetWorkspaceSize");
      if (!executor)
        throw std::runtime_error("Ascend Copy returned no executor");
    }
    [[maybe_unused]] const auto submit_status = submission_.submit(stream, bytes, executor);
    if constexpr (Checked)
      check(submit_status, "aclnnInplaceCopy");
  }

private:
  CopySubmission submission_;
};

} // namespace infini::ops::ascend::aclnn
