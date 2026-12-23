#ifndef INFINI_OPS_ASCEND_INPLACE_PARTIAL_ROTARY_MUL_KERNEL_H_
#define INFINI_OPS_ASCEND_INPLACE_PARTIAL_ROTARY_MUL_KERNEL_H_

#include <array>
#include <memory>
#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_inplace_partial_rotary_mul.h"
#include "base/inplace_partial_rotary_mul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/ops/mul/kernel.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<InplacePartialRotaryMul, Device::Type::kAscend, 0>
    : public InplacePartialRotaryMul {
 public:
  static bool supports(Tensor x, const Tensor cos, const Tensor sin,
                       int64_t mode, int64_t slice_begin, int64_t slice_end,
                       bool inverse) {
    return x.device().type() == Device::Type::kAscend && x.ndim() == 4 &&
           x.device() == cos.device() && x.device() == sin.device() &&
           cos.shape() == sin.shape() && cos.dtype() == sin.dtype() &&
           mode >= 0 && mode <= 3 && slice_begin >= 0 &&
           slice_end > slice_begin &&
           slice_end <= static_cast<int64_t>(x.shape().back()) &&
           x.IsContiguous() && cos.IsContiguous() && sin.IsContiguous();
  }

  Operator(Tensor x, const Tensor cos, const Tensor sin, int64_t mode,
           int64_t slice_begin, int64_t slice_end, bool inverse)
      : InplacePartialRotaryMul(x, cos, sin, mode, slice_begin, slice_end,
                                inverse),
        x_cache_(x),
        cos_cache_(cos),
        sin_cache_(sin),
        slice_{slice_begin, slice_end},
        mode_(mode),
        t_x_(x_cache_.get(x.data())),
        t_cos_(cos_cache_.get(const_cast<void*>(cos.data()))),
        t_sin_(sin_cache_.get(const_cast<void*>(sin.data()))) {
    if (!supports(x, cos, sin, mode, slice_begin, slice_end, inverse)) {
      throw std::invalid_argument(
          "unsupported Ascend InplacePartialRotaryMul operands");
    }
    if (inverse) {
      negate_ = std::make_unique<Negate>(sin, -1.0, sin);
    }
    slice_array_ = aclCreateIntArray(slice_.data(), slice_.size());
    if (slice_array_ == nullptr) {
      throw std::runtime_error("InplacePartialRotaryMul slice creation failed");
    }
    ascend::CheckAcl(aclnnInplacePartialRotaryMulGetWorkspaceSize(
                         t_x_, t_cos_, t_sin_, mode, slice_array_,
                         &workspace_size_, &executor_),
                     "InplacePartialRotaryMul workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "InplacePartialRotaryMul repeatable executor");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    x_cache_.release();
    cos_cache_.release();
    sin_cache_.release();
    // The repeatable executor retains slice_array_; keep both alive together.
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor x, const Tensor cos, const Tensor sin, int64_t mode,
                  int64_t slice_begin, int64_t slice_end,
                  bool inverse) const override {
    if (!supports(x, cos, sin, mode, slice_begin, slice_end, inverse) ||
        mode != mode_ || inverse != static_cast<bool>(negate_) ||
        slice_begin != slice_[0] || slice_end != slice_[1]) {
      throw std::invalid_argument(
          "unsupported Ascend InplacePartialRotaryMul operands");
    }
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 0, t_x_, x.data()),
                     "InplacePartialRotaryMul x address");
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 1, t_cos_,
                                           const_cast<void*>(cos.data())),
                     "InplacePartialRotaryMul cos address");
    auto* sine = const_cast<void*>(sin.data());
    if (negate_) {
      sine = ascend::GetWorkspacePool()
                 .Ensure(static_cast<aclrtStream>(stream_),
                         sin.numel() * kDataTypeToSize.at(sin.dtype()),
                         "inverse_rope_sin")
                 .buf;
      Tensor negative{sine, sin.shape(), sin.dtype(), sin.device()};
      negate_->set_stream(stream_);
      (*negate_)(sin, -1.0, negative);
    }
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 2, t_sin_, sine),
                     "InplacePartialRotaryMul sin address");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "inplace_partial_rotary_mul");
    ascend::CheckAcl(aclnnInplacePartialRotaryMul(arena.buf, workspace_size_,
                                                  executor_, stream),
                     "InplacePartialRotaryMul execution");
  }

 private:
  using Negate = infini::ops::Operator<Mul, Device::Type::kAscend>;

  std::unique_ptr<Negate> negate_;

  mutable ascend::AclTensorCache x_cache_;

  mutable ascend::AclTensorCache cos_cache_;

  mutable ascend::AclTensorCache sin_cache_;

  std::array<int64_t, 2> slice_;

  int64_t mode_{0};

  aclTensor* t_x_{nullptr};

  aclTensor* t_cos_{nullptr};

  aclTensor* t_sin_{nullptr};

  aclIntArray* slice_array_{nullptr};

  mutable aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
