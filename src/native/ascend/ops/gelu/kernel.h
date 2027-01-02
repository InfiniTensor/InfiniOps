#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/common.h"
#include "native/ascend/staging_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out),
        in_cache_(input),
        out_cache_(out),
        staged_cache_(ascend::MakeContiguousCache(input)) {
    assert(input_shape_ == out_shape_ &&
           "`Gelu` input and output shapes must match");
    assert(input_type_ == out_type_ &&
           "`Gelu` input and output dtypes must match");
    assert(input.device() == out.device() &&
           "`Gelu` input and output devices must match");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
    staged_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    const int64_t approx = approximate == "tanh" ? 1 : 0;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_cache_,
                                 "ascend_gelu_stage", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!executor_ || approx != planned_approx_) {
      // First call builds a repeatable executor for this approximation value.
      planned_approx_ = approx;
      ascend::CheckAcl(aclnnGeluV2GetWorkspaceSize(t_in, approx, t_out,
                                                   &ws_size_, &executor_),
                       "Gelu workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "Gelu repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, t_in, input_data),
                       "Gelu input address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                       "Gelu output address");
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(aclnnGeluV2(arena.buf, ws_size_, executor_, stream),
                     "Gelu execution");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache staged_cache_;
  mutable aclOpExecutor* executor_ = nullptr;
  mutable uint64_t ws_size_ = 0;
  mutable int64_t planned_approx_ = -1;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_GELU_KERNEL_H_
