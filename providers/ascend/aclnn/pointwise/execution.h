#pragma once

#include "../common/native_backend.h"
#include "mul_submission.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_mul.h"

#include <cstdint>

namespace infini::ops::ascend::aclnn {

struct CastSubmission {
  struct Tensors {
    aclTensor *input;
    aclTensor *out;
  };

  static constexpr const char *query_name = "aclnnCastGetWorkspaceSize";
  static constexpr const char *execute_name = "aclnnCast";
  static constexpr const char *missing_executor = "Ascend Cast returned no executor";
  static constexpr auto execute = aclnnCast;

  CastSubmission(const Tensor &input, const Tensor &out)
      : input(input), out(out), type(ToAclDtype(out.dtype())) {}

  int query(const Tensors &tensors, std::uint64_t *bytes, aclOpExecutor **executor) const {
    return aclnnCastGetWorkspaceSize(tensors.input, type, tensors.out, bytes, executor);
  }

  template <bool Checked>
  Tensors bind_views(const Tensor &x, const Tensor &y) const {
    return {bind_descriptor<Checked>(input, x), bind_descriptor<Checked>(out, y)};
  }

  void rebind(aclOpExecutor *executor, const Tensors &tensors,
               const Tensor &x, const Tensor &y) const {
    aclSetInputTensorAddr(executor, 0, tensors.input, const_cast<void *>(x.data()));
    aclSetOutputTensorAddr(executor, 0, tensors.out, const_cast<void *>(y.data()));
  }

  void release_descriptors() { input.release(); out.release(); }

  static bool runtime_alive() { return NativeBackend::runtime_alive(); }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes) {
    return NativeBackend::workspace(stream, bytes);
  }

  mutable AclTensorCache input, out;
  aclDataType type;
};

using MulSubmission = MulSubmissionFor<NativeBackend>;

} // namespace infini::ops::ascend::aclnn
