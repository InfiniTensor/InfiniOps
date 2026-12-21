#ifndef INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_
#define INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_argmax.h"
#include "aclnnop/aclnn_cast.h"
#include "base/argmax.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// Greedy reduction over one vocabulary vector or a batch of vocabulary rows.
// CANN ArgMax requires promoting BF16 before reduction.
template <>
class Operator<Argmax, Device::Type::kAscend> : public Argmax {
 public:
  Operator(const Tensor input, const std::optional<int64_t> dim,
           const bool keepdim, Tensor out)
      : Argmax(input, dim, keepdim, out),
        input_cache_(input),
        out_cache_(out),
        axis_(input.ndim() == 2 ? 1 : 0),
        use_cast_(input.dtype() == DataType::kBFloat16) {
    const bool vector = input.ndim() == 1 && !dim.has_value() &&
                        out.ndim() == 0 && out.numel() == 1;
    const bool batch = input.ndim() == 2 && dim.has_value() &&
                       (*dim == 1 || *dim == -1) && out.ndim() == 1 &&
                       out.numel() == input.shape()[0];
    if ((!vector && !batch) || keepdim || !input.IsContiguous() ||
        !out.IsContiguous() || input.numel() == 0 ||
        input.device() != out.device() || out.dtype() != DataType::kInt64 ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32)) {
      throw std::invalid_argument("unsupported Ascend Argmax layout");
    }

    if (use_cast_) {
      const auto bytes = input.numel() * sizeof(float);
      ascend::CheckAcl(
          aclrtMalloc(&cast_data_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
          "Argmax BF16 promotion buffer");
      cast_cache_ = ascend::AclTensorCache(
          std::vector<int64_t>(input.shape().begin(), input.shape().end()),
          ACL_FLOAT, cast_data_);
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    input_cache_.release();
    out_cache_.release();
    if (use_cast_) {
      cast_cache_.release();
      aclrtFree(cast_data_);
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    (void)dim;
    (void)keepdim;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_input = input_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());
    aclTensor* t_arg_input = t_input;

    if (use_cast_) {
      auto t_cast = cast_cache_.get(cast_data_);
      t_arg_input = t_cast;
      if (!cast_executor_) {
        ascend::CheckAcl(
            aclnnCastGetWorkspaceSize(t_input, ACL_FLOAT, t_cast,
                                      &cast_ws_size_, &cast_executor_),
            "Argmax BF16 cast workspace query");
        ascend::CheckAcl(aclSetAclOpExecutorRepeatable(cast_executor_),
                         "Argmax repeatable cast executor");
      } else {
        ascend::CheckAcl(aclSetInputTensorAddr(cast_executor_, 0, t_input,
                                               const_cast<void*>(input.data())),
                         "Argmax cast input address");
        ascend::CheckAcl(
            aclSetOutputTensorAddr(cast_executor_, 0, t_cast, cast_data_),
            "Argmax cast output address");
      }
    }

    if (!argmax_executor_) {
      ascend::CheckAcl(
          aclnnArgMaxGetWorkspaceSize(t_arg_input, axis_, false, t_out,
                                      &argmax_ws_size_, &argmax_executor_),
          "Argmax workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(argmax_executor_),
                       "Argmax repeatable executor");
    } else {
      auto arg_input_data = use_cast_ ? cast_data_ : input.data();
      ascend::CheckAcl(aclSetInputTensorAddr(argmax_executor_, 0, t_arg_input,
                                             const_cast<void*>(arg_input_data)),
                       "Argmax input address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(argmax_executor_, 0, t_out, out.data()),
          "Argmax output address");
    }

    auto workspace_size = std::max(cast_ws_size_, argmax_ws_size_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    if (use_cast_) {
      ascend::CheckAcl(
          aclnnCast(arena.buf, cast_ws_size_, cast_executor_, stream),
          "Argmax BF16 cast");
    }
    ascend::CheckAcl(
        aclnnArgMax(arena.buf, argmax_ws_size_, argmax_executor_, stream),
        "Argmax execution");
  }

 private:
  mutable ascend::AclTensorCache input_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache cast_cache_;
  int64_t axis_{0};
  bool use_cast_{false};
  void* cast_data_{nullptr};
  mutable aclOpExecutor* cast_executor_{nullptr};
  mutable uint64_t cast_ws_size_{0};
  mutable aclOpExecutor* argmax_executor_{nullptr};
  mutable uint64_t argmax_ws_size_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_
