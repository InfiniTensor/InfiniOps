#pragma once

#include <stdexcept>

#include "aclnnop/aclnn_dynamic_quant.h"
#include "base/dynamic_quant_i8.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<DynamicQuantI8, Device::Type::kAscend, 0>
    : public DynamicQuantI8 {
 public:
  static bool supports(const Tensor input, Tensor packed, Tensor scale) {
    return input.device().type() == Device::Type::kAscend &&
           packed.device() == input.device() &&
           scale.device() == input.device() && input.ndim() == 2 &&
           input.shape()[0] > 0 && input.shape()[1] > 0 &&
           (input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16) &&
           packed.dtype() == DataType::kInt8 &&
           packed.shape() == input.shape() &&
           scale.dtype() == DataType::kFloat32 &&
           scale.shape() == Tensor::Shape{input.shape()[0]} &&
           input.IsContiguous() && packed.IsContiguous() &&
           scale.IsContiguous();
  }

  Operator(const Tensor input, Tensor packed, Tensor scale)
      : DynamicQuantI8(input, packed, scale),
        input_cache_(input),
        packed_cache_(packed),
        scale_cache_(scale) {
    if (!supports(input, packed, scale)) {
      throw std::invalid_argument("unsupported Ascend DynamicQuantI8 operands");
    }
    auto* x = input_cache_.get(const_cast<void*>(input.data()));
    auto* y = packed_cache_.get(packed.data());
    auto* row_scale = scale_cache_.get(scale.data());
    ascend::CheckAcl(
        aclnnDynamicQuantGetWorkspaceSize(x, nullptr, y, row_scale,
                                          &workspace_size_, &executor_),
        "DynamicQuantI8 workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "DynamicQuantI8 repeatable executor setup");
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;
    input_cache_.release();
    packed_cache_.release();
    scale_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor packed,
                  Tensor scale) const override {
    auto* x = const_cast<void*>(input.data());
    auto* y = packed.data();
    auto* row_scale = scale.data();
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, 0, input_cache_.get(x), x),
        "DynamicQuantI8 input address");
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 0, packed_cache_.get(y), y),
        "DynamicQuantI8 packed address");
    ascend::CheckAcl(AclSetOutputTensorAddr(
                         executor_, 1, scale_cache_.get(row_scale), row_scale),
                     "DynamicQuantI8 scale address");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "dynamic_quant_i8");
    ascend::CheckAcl(
        aclnnDynamicQuant(arena.buf, workspace_size_, executor_, stream),
        "DynamicQuantI8 execution");
  }

 private:
  mutable ascend::AclTensorCache input_cache_;

  mutable ascend::AclTensorCache packed_cache_;

  mutable ascend::AclTensorCache scale_cache_;

  aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace infini::ops
