#pragma once

#include <infini/ops/runtime.h>
#include "../common/descriptor_execution.h"
#include "aclnnop/aclnn_mul.h"

namespace infini::ops::ascend::aclnn {

template <class Backend>
struct MulSubmissionFor {
  struct Tensors {
    aclTensor *input;
    aclTensor *other;
    aclTensor *out;
  };

  static constexpr const char *query_name = "aclnnMulGetWorkspaceSize";
  static constexpr const char *execute_name = "aclnnMul";
  static constexpr const char *missing_executor = "Ascend Mul returned no executor";
  static constexpr auto execute = aclnnMul;

  MulSubmissionFor(const Tensor &input, const Tensor &other, const Tensor &out)
      : input(input), other(other), out(out) {}

  int query(const Tensors &tensors, std::uint64_t *bytes, aclOpExecutor **executor) const {
    return aclnnMulGetWorkspaceSize(tensors.input, tensors.other, tensors.out, bytes, executor);
  }

  template <bool Checked>
  Tensors bind_views(const Tensor &x, const Tensor &other_view, const Tensor &y) const {
    return {bind_descriptor<Checked>(input, x), bind_descriptor<Checked>(other, other_view),
            bind_descriptor<Checked>(out, y)};
  }

  void rebind(aclOpExecutor *executor, const Tensors &tensors,
               const Tensor &x, const Tensor &other_view, const Tensor &y) const {
    aclSetInputTensorAddr(executor, 0, tensors.input, const_cast<void *>(x.data()));
    aclSetInputTensorAddr(executor, 1, tensors.other, const_cast<void *>(other_view.data()));
    aclSetOutputTensorAddr(executor, 0, tensors.out, const_cast<void *>(y.data()));
  }

  void release_descriptors() { input.release(); other.release(); out.release(); }

  static bool runtime_alive() { return Backend::runtime_alive(); }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes) {
    return Backend::workspace(stream, bytes);
  }

  mutable typename Backend::TensorCache input, other, out;
};

} // namespace infini::ops::ascend::aclnn
