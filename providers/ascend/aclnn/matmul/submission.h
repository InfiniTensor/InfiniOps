#pragma once

#include <infini/ops/runtime.h>

#include "../common/descriptor_execution.h"
#include "aclnnop/aclnn_matmul.h"

namespace infini::ops::ascend::aclnn {

template <class Backend>
struct MatmulSubmission {
  struct Tensors {
    aclTensor *input;
    aclTensor *other;
    aclTensor *out;
  };

  static constexpr const char *query_name = "aclnnMatmulGetWorkspaceSize";
  static constexpr const char *execute_name = "aclnnMatmul";
  static constexpr const char *missing_executor = "Ascend Matmul returned no executor";
  static constexpr auto execute = aclnnMatmul;

  MatmulSubmission(const Tensor &input, const Tensor &other, const Tensor &out)
      : input_(input), other_(other), out_(out) {}

  static int query(const Tensors &tensors, std::uint64_t *bytes, aclOpExecutor **executor) {
    constexpr std::int8_t cube_math_type = 1;
    return aclnnMatmulGetWorkspaceSize(tensors.input, tensors.other, tensors.out,
                                       cube_math_type, bytes, executor);
  }

  template <bool Checked>
  Tensors bind_views(const Tensor &input, const Tensor &other, const Tensor &out) const {
    return {bind_descriptor<Checked>(input_, input), bind_descriptor<Checked>(other_, other),
            bind_descriptor<Checked>(out_, out)};
  }

  static void rebind(aclOpExecutor *executor, const Tensors &tensors,
                     const Tensor &input, const Tensor &other, const Tensor &out) {
    aclSetInputTensorAddr(executor, 0, tensors.input, const_cast<void *>(input.data()));
    aclSetInputTensorAddr(executor, 1, tensors.other, const_cast<void *>(other.data()));
    aclSetOutputTensorAddr(executor, 0, tensors.out, const_cast<void *>(out.data()));
  }

  void release_descriptors() noexcept {
    input_.release();
    other_.release();
    out_.release();
  }

  static bool runtime_alive() { return Backend::runtime_alive(); }
  static auto &workspace(aclrtStream stream, std::uint64_t bytes) {
    return Backend::workspace(stream, bytes);
  }

private:
  mutable typename Backend::TensorCache input_, other_, out_;
};

} // namespace infini::ops::ascend::aclnn
