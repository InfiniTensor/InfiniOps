#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_addmm.h"
#include "aclnnop/aclnn_baddbmm.h"

namespace infini::ops::ascend::aclnn {

class ContextGemmSubmission {
public:
  struct Tensors {
    aclTensor *self;
    aclTensor *a;
    aclTensor *b;
    aclTensor *out;
  };

  ContextGemmSubmission(const Tensor &a, const Tensor &b, const Tensor &out,
                 bool trans_a, bool trans_b, bool batched, float alpha)
      : ContextGemmSubmission(out, a, b, out, trans_a, trans_b, batched, alpha, 0.0f) {}

  ContextGemmSubmission(const Tensor &self, const Tensor &a, const Tensor &b,
                 const Tensor &out, bool trans_a, bool trans_b, bool batched,
                 float alpha, float beta)
      : batched_(batched), alpha_(alpha), beta_(beta), self_(self), a_(a, trans_a),
        b_(b, trans_b), out_(out) {
    alpha_scalar_ = aclCreateScalar(&alpha_, ACL_FLOAT);
    beta_scalar_ = aclCreateScalar(&beta_, ACL_FLOAT);
  }

  ~ContextGemmSubmission() {
    if (alpha_scalar_ || beta_scalar_)
      release_scalars(IsAclRuntimeAlive());
  }

  bool has_scalars() const { return alpha_scalar_ && beta_scalar_; }

  Tensors bind(void *a, void *b, void *out) const {
    return bind(out, a, b, out);
  }

  Tensors bind(void *self, void *a, void *b, void *out) const {
    return {self_.get(self), a_.get(a), b_.get(b), out_.get(out)};
  }

  void release_descriptors(bool destroy) {
    for (auto *descriptor : {&self_, &a_, &b_, &out_}) {
      if (destroy)
        descriptor->destroy();
      else
        descriptor->release();
    }
  }

  void release_scalars(bool runtime_alive) noexcept {
    if (runtime_alive && alpha_scalar_)
      aclDestroyScalar(alpha_scalar_);
    if (runtime_alive && beta_scalar_)
      aclDestroyScalar(beta_scalar_);
    alpha_scalar_ = nullptr;
    beta_scalar_ = nullptr;
  }

  int query(Tensors tensors, std::uint64_t *bytes, aclOpExecutor **executor) const {
    if (batched_)
      return aclnnBaddbmmGetWorkspaceSize(tensors.self, tensors.a, tensors.b, beta_scalar_,
                                         alpha_scalar_, tensors.out, 0, bytes, executor);
    return aclnnAddmmGetWorkspaceSize(tensors.self, tensors.a, tensors.b, beta_scalar_,
                                     alpha_scalar_, tensors.out, 0, bytes, executor);
  }

  int launch(aclrtStream stream, std::uint64_t bytes, aclOpExecutor *executor) const {
    auto &workspace = GetWorkspacePool().Ensure(stream, bytes);
    if (bytes && (!workspace.buf || workspace.capacity < bytes))
      throw std::runtime_error("Ascend GEMM private workspace allocation failed");
    return launch(stream, workspace.buf, bytes, executor);
  }

  // Typed Plans may supply a host-owned, stream-ordered workspace lease.
  // Existing GEMM and compatibility callers retain their original pool path.
  int launch(aclrtStream stream, void *workspace, std::uint64_t bytes,
             aclOpExecutor *executor) const {
    return batched_ ? aclnnBaddbmm(workspace, bytes, executor, stream)
                    : aclnnAddmm(workspace, bytes, executor, stream);
  }

private:
  bool batched_;
  float alpha_;
  float beta_ = 0.0f;
  aclScalar *alpha_scalar_ = nullptr;
  aclScalar *beta_scalar_ = nullptr;
  mutable AclTensorCache self_, a_, b_, out_;
};

} // namespace infini::ops::ascend::aclnn
