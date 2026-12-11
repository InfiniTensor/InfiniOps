#pragma once

#include "../common/native_backend.h"
#include "../common/descriptor_execution.h"
#include "aclnnop/aclnn_softmax.h"

#include <cstdint>

namespace infini::ops::ascend::aclnn {

struct SoftmaxSubmission {
  struct Tensors {
    aclTensor *input;
    aclTensor *out;
  };

  static constexpr const char *query_name = "aclnnSoftmaxGetWorkspaceSize";
  static constexpr const char *execute_name = "aclnnSoftmax";
  static constexpr const char *missing_executor = "Ascend Softmax returned no executor";
  static constexpr auto execute = aclnnSoftmax;

  SoftmaxSubmission(const Tensor &input, int64_t axis, const Tensor &out)
      : input(input), out(out), axis(axis) {}

  int query(const Tensors &tensors, std::uint64_t *bytes,
            aclOpExecutor **executor) const {
    return aclnnSoftmaxGetWorkspaceSize(tensors.input, axis, tensors.out, bytes, executor);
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
  int64_t axis;
};

} // namespace infini::ops::ascend::aclnn
