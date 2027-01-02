#ifndef INFINI_OPS_ASCEND_MUL_KERNEL_H_
#define INFINI_OPS_ASCEND_MUL_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_mul.h"
#include "base/mul.h"
#include "native/ascend/common.h"
#include "native/ascend/staging_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kAscend> : public Mul {
 public:
  Operator(const Tensor input, const Tensor other, Tensor out)
      : Mul(input, other, out),
        in_cache_(input),
        oth_cache_(other),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)),
        staged_oth_cache_(ascend::MakeContiguousCache(other)) {}

  Operator(const Tensor input, const double other, Tensor out)
      : Mul(input, other, out),
        in_cache_(input),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)) {
    scalar_storage_ = static_cast<float>(other);
    scalar_ = aclCreateScalar(&scalar_storage_, ACL_FLOAT);
    assert(scalar_ != nullptr && "`AscendMul` failed to create scalar.");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    // Null cached descriptors — see `AclTensorCache::release()`.
    in_cache_.release();
    oth_cache_.release();
    out_cache_.release();
    staged_in_cache_.release();
    staged_oth_cache_.release();
    if (scalar_) aclDestroyScalar(scalar_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* other_data = const_cast<void*>(other.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    aclTensor* t_other;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_in_cache_,
                                 "ascend_mul_stage_in", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    if (other.data() == out.data()) {
      t_other =
          ascend::StageTensor(other, oth_cache_, staged_oth_cache_,
                              "ascend_mul_stage_other", stream, staged_data);
      other_data = staged_data;
    } else {
      t_other = oth_cache_.get(other_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!tensor_executor_) {
      aclnnMulGetWorkspaceSize(t_in, t_other, t_out, &tensor_ws_size_,
                               &tensor_executor_);
      aclSetAclOpExecutorRepeatable(tensor_executor_);
    } else {
      aclSetInputTensorAddr(tensor_executor_, 0, t_in, input_data);
      aclSetInputTensorAddr(tensor_executor_, 1, t_other, other_data);
      aclSetOutputTensorAddr(tensor_executor_, 0, t_out, out.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, tensor_ws_size_);
    aclnnMul(arena.buf, tensor_ws_size_, tensor_executor_, stream);
  }

  void operator()(const Tensor input, const double /*other*/,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_in_cache_,
                                 "ascend_mul_stage_in", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!scalar_executor_) {
      aclnnMulsGetWorkspaceSize(t_in, scalar_, t_out, &scalar_ws_size_,
                                &scalar_executor_);
      aclSetAclOpExecutorRepeatable(scalar_executor_);
    } else {
      aclSetInputTensorAddr(scalar_executor_, 0, t_in, input_data);
      aclSetOutputTensorAddr(scalar_executor_, 0, t_out, out.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, scalar_ws_size_);
    aclnnMuls(arena.buf, scalar_ws_size_, scalar_executor_, stream);
  }

 private:
  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache oth_cache_;

  mutable ascend::AclTensorCache out_cache_;

  mutable ascend::AclTensorCache staged_in_cache_;

  mutable ascend::AclTensorCache staged_oth_cache_;

  mutable aclOpExecutor* tensor_executor_ = nullptr;

  mutable uint64_t tensor_ws_size_ = 0;

  mutable aclOpExecutor* scalar_executor_ = nullptr;

  mutable uint64_t scalar_ws_size_ = 0;

  float scalar_storage_ = 1.0f;

  aclScalar* scalar_ = nullptr;
};

}  // namespace infini::ops

#endif
