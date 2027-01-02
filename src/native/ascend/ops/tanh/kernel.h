#ifndef INFINI_OPS_ASCEND_TANH_KERNEL_H_
#define INFINI_OPS_ASCEND_TANH_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_tanh.h"
#include "base/tanh.h"
#include "native/ascend/common.h"
#include "native/ascend/staging_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kAscend> : public Tanh {
 public:
  Operator(const Tensor input, Tensor out)
      : Tanh(input, out),
        in_cache_(input),
        out_cache_(out),
        staged_cache_(ascend::MakeContiguousCache(input)) {
    assert(input_shape_ == out_shape_ &&
           "`Tanh` input and output shapes must match");
    assert(input_type_ == out_type_ &&
           "`Tanh` input and output dtypes must match");
    assert(input.device() == out.device() &&
           "`Tanh` input and output devices must match");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
    staged_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_cache_,
                                 "ascend_tanh_stage", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      ascend::CheckAcl(
          aclnnTanhGetWorkspaceSize(t_in, t_out, &ws_size_, &executor_),
          "Tanh workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "Tanh repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, t_in, input_data),
                       "Tanh input address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                       "Tanh output address");
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(aclnnTanh(arena.buf, ws_size_, executor_, stream),
                     "Tanh execution");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache staged_cache_;
  mutable aclOpExecutor* executor_ = nullptr;
  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_TANH_KERNEL_H_
