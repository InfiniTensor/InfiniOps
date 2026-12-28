#pragma once

#include <infini/ops/runtime.h>
#include "../common/status.h"
#include "aclnnop/aclnn_add.h"

#include <cassert>
#include <cstdint>

namespace infini::ops::ascend::aclnn {

struct NativeBackend;

template <class Backend>
class AddSubmissionFor {
public:
  AddSubmissionFor(const Tensor &input, const Tensor &other, const Tensor &out,
                double alpha)
      : input(input), other(other), out(out) {
    // CANN retains the scalar's address. The submission stays in its plan.
    if (Backend::is_integer(input.dtype())) {
      assert(alpha == static_cast<std::int64_t>(alpha) &&
             "operator `Add` requires integral `alpha` for integer tensors");
      int_alpha_ = static_cast<std::int64_t>(alpha);
      alpha_ = aclCreateScalar(&int_alpha_, ACL_INT64);
    } else {
      float_alpha_ = static_cast<float>(alpha);
      alpha_ = aclCreateScalar(&float_alpha_, ACL_FLOAT);
    }
  }

  AddSubmissionFor(const AddSubmissionFor &) = delete;
  AddSubmissionFor &operator=(const AddSubmissionFor &) = delete;
  ~AddSubmissionFor() {
    if (alpha_)
      release_scalar(Backend::runtime_alive());
  }

  void release_scalar(bool runtime_alive) noexcept {
    if (runtime_alive && alpha_)
      aclDestroyScalar(alpha_);
    alpha_ = nullptr;
  }

  bool has_alpha() const { return alpha_ != nullptr; }

  int query(aclTensor *a, aclTensor *b, aclTensor *y, std::uint64_t *bytes,
            aclOpExecutor **executor) const {
    return aclnnAddGetWorkspaceSize(a, b, alpha_, y, bytes, executor);
  }

  static int submit(aclrtStream stream, std::uint64_t bytes, aclOpExecutor *executor) {
    auto &workspace = Backend::workspace(stream, bytes);
    return submit_with_workspace(stream, workspace.buf, bytes, executor);
  }

  static int submit_with_workspace(aclrtStream stream, void *workspace, std::uint64_t bytes,
                                   aclOpExecutor *executor) {
    return aclnnAdd(workspace, bytes, executor, stream);
  }

  mutable typename Backend::TensorCache input, other, out;

private:
  float float_alpha_ = 1.0f;
  std::int64_t int_alpha_ = 1;
  aclScalar *alpha_ = nullptr;
};

using AddSubmission = AddSubmissionFor<NativeBackend>;

} // namespace infini::ops::ascend::aclnn
