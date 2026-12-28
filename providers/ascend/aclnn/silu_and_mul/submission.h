#pragma once

#include "../common/launch.h"
#include "aclnn_copy.h"
#include "aclnnop/aclnn_swi_glu.h"

#include <optional>
#include <vector>

namespace infini::ops::ascend::aclnn {

// Submission order, repeatable executor bindings and staging come from the
// fixed 1ca4777 Ascend SiluAndMul implementation.
class SiluAndMulSubmission {
  mutable EagerWorkspace staging_, eager_;
public:
  SiluAndMulSubmission(const Tensor &input, const Tensor &out, bool checked = false)
      : input_(input), out_(out), checked_(checked), needs_copy_(!out.IsContiguous()),
        staging_dtype_(out.dtype()), staging_bytes_(
            needs_copy_ ? out.numel() * kDataTypeToSize.at(out.dtype()) : 0) {}

  ~SiluAndMulSubmission() {
    if (!IsAclRuntimeAlive())
      return;
    input_.release();
    out_.release();
    if (staging_cache_)
      staging_cache_->release();
  }

  void run(aclrtStream stream, const Tensor &input, const Tensor &out,
           Tensor::ShapeView prepared_out_shape, const Context *ctx = nullptr) const {
    auto *input_address = const_cast<void *>(input.data());
    auto *out_address = const_cast<void *>(out.data());
    auto *t_input = input_.get(input_address);
    auto *t_out = out_.get(out_address);
    auto *t_swiglu_out = t_out;
    auto *swiglu_out_address = out_address;
    if (checked_ && (!t_input || !t_out))
      throw std::runtime_error("Ascend packed SiLU could not bind its tensor descriptors");

    if (needs_copy_) {
      auto *staging = staging_.get(ctx, stream, staging_bytes_, "silu_and_mul_output");
      if (!staging_cache_) {
        std::vector<int64_t> shape(prepared_out_shape.begin(), prepared_out_shape.end());
        staging_cache_.emplace(shape, ToAclDtype(staging_dtype_), staging);
      }
      t_swiglu_out = staging_cache_->get(staging);
      swiglu_out_address = staging;
    }

    if (!swiglu_exec_) {
      aclOpExecutor *executor = nullptr;
      const auto status = aclnnSwiGluGetWorkspaceSize(t_input, -1, t_swiglu_out, &swiglu_bytes_, &executor);
      if (checked_) {
        check(status, "query Ascend packed SiLU workspace");
        if (!executor)
          throw std::runtime_error("Ascend packed SiLU returned no executor");
      }
      verify(aclSetAclOpExecutorRepeatable(executor), "enable Ascend packed SiLU executor reuse");
      swiglu_exec_ = executor;
    } else {
      verify(aclSetInputTensorAddr(swiglu_exec_, 0, t_input, input_address), "bind Ascend packed SiLU input");
      verify(aclSetOutputTensorAddr(swiglu_exec_, 0, t_swiglu_out, swiglu_out_address), "bind Ascend packed SiLU output");
    }
    auto *arena = eager_.get(ctx, stream, swiglu_bytes_);
    verify(aclnnSwiGlu(arena, swiglu_bytes_, swiglu_exec_, stream), "submit Ascend packed SiLU");

    if (needs_copy_) {
      if (!copy_exec_) {
        aclnnInplaceCopyGetWorkspaceSize(t_out, t_swiglu_out, &copy_bytes_, &copy_exec_);
        aclSetAclOpExecutorRepeatable(copy_exec_);
      } else {
        aclSetInputTensorAddr(copy_exec_, 0, t_out, out_address);
        aclSetInputTensorAddr(copy_exec_, 1, t_swiglu_out, swiglu_out_address);
      }
      auto *copy_arena = eager_.get(ctx, stream, copy_bytes_);
      aclnnInplaceCopy(copy_arena, copy_bytes_, copy_exec_, stream);
    }
  }

private:
  void verify(int status, const char *operation) const {
    if (checked_)
      check(status, operation);
  }

  mutable AclTensorCache input_, out_;
  mutable std::optional<AclTensorCache> staging_cache_;
  const bool checked_;
  bool needs_copy_;
  DataType staging_dtype_;
  uint64_t staging_bytes_;
  mutable aclOpExecutor *swiglu_exec_ = nullptr;
  mutable uint64_t swiglu_bytes_ = 0;
  mutable aclOpExecutor *copy_exec_ = nullptr;
  mutable uint64_t copy_bytes_ = 0;
};

} // namespace infini::ops::ascend::aclnn
