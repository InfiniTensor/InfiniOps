#ifndef INFINI_OPS_ASCEND_MUL_KERNEL_H_
#define INFINI_OPS_ASCEND_MUL_KERNEL_H_

#include <cmath>
#include <memory>
#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_mul.h"
#include "base/mul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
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
        out_cache_(out) {}

  Operator(const Tensor input, const double other, Tensor out)
      : Mul(input, other, out),
        in_cache_(input),
        oth_cache_(input),
        out_cache_(out),
        scalar_storage_(static_cast<float>(other)) {
    const auto dtype = input.dtype();
    if (input.device() != out.device() || input.shape() != out.shape() ||
        dtype != out.dtype() || !std::isfinite(scalar_storage_) ||
        (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
         dtype != DataType::kFloat32)) {
      throw std::invalid_argument("unsupported Ascend scalar Mul operands");
    }
    scalar_.reset(aclCreateScalar(&scalar_storage_, ACL_FLOAT));
    if (!scalar_) throw std::runtime_error("could not create Mul scalar");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) {
      scalar_.release();
      return;
    }

    // Null cached descriptors — see `AclTensorCache::release()`.
    in_cache_.release();
    oth_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_oth = oth_cache_.get(const_cast<void*>(other.data()));
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      aclnnMulGetWorkspaceSize(t_in, t_oth, t_out, &ws_size_, &executor_);
      aclSetAclOpExecutorRepeatable(executor_);
    } else {
      aclSetInputTensorAddr(executor_, 0, t_in,
                            const_cast<void*>(input.data()));
      aclSetInputTensorAddr(executor_, 1, t_oth,
                            const_cast<void*>(other.data()));
      aclSetOutputTensorAddr(executor_, 0, t_out, out.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    aclnnMul(arena.buf, ws_size_, executor_, stream);
  }

  void operator()(const Tensor input, const double other,
                  Tensor out) const override {
    if (static_cast<float>(other) != scalar_storage_) {
      throw std::invalid_argument("scalar Mul changed its recorded multiplier");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto* x = const_cast<void*>(input.data());
    auto* y = out.data();
    auto* t_in = in_cache_.get(x);
    auto* t_out = out_cache_.get(y);
    if (!executor_) {
      ascend::CheckAcl(aclnnMulsGetWorkspaceSize(t_in, scalar_.get(), t_out,
                                                 &ws_size_, &executor_),
                       "scalar Mul workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "scalar Mul repeatable executor setup");
    } else {
      ascend::CheckAcl(AclSetInputTensorAddr(executor_, 0, t_in, x),
                       "scalar Mul input address");
      ascend::CheckAcl(AclSetOutputTensorAddr(executor_, 0, t_out, y),
                       "scalar Mul output address");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(aclnnMuls(arena.buf, ws_size_, executor_, stream),
                     "scalar Mul execution");
  }

 private:
  struct DestroyScalar {
    void operator()(aclScalar* value) const { aclDestroyScalar(value); }
  };

  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache oth_cache_;

  mutable ascend::AclTensorCache out_cache_;

  float scalar_storage_{0.0F};
  std::unique_ptr<aclScalar, DestroyScalar> scalar_;

  mutable aclOpExecutor* executor_ = nullptr;

  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
