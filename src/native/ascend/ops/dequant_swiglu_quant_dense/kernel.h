#pragma once

#include <cmath>
#include <stdexcept>

#include "aclnnop/aclnn_dequant_swiglu_quant_v2.h"
#include "base/dequant_swiglu_quant_dense.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<DequantSwigluQuantDense, Device::Type::kAscend, 0>
    : public DequantSwigluQuantDense {
 public:
  static bool supports(const Tensor accumulator, const Tensor weight_scale,
                       const Tensor activation_scale, double clamp,
                       Tensor packed, Tensor scale) {
    if (accumulator.device().type() != Device::Type::kAscend ||
        accumulator.ndim() != 2 || accumulator.dtype() != DataType::kInt32 ||
        !std::isfinite(clamp) || clamp < 0.0) {
      return false;
    }
    const auto rows = accumulator.shape()[0];
    const auto columns = accumulator.shape()[1];
    return rows > 0 && columns > 0 && columns % 2 == 0 &&
           packed.device() == accumulator.device() &&
           scale.device() == accumulator.device() &&
           weight_scale.device() == accumulator.device() &&
           activation_scale.device() == accumulator.device() &&
           packed.dtype() == DataType::kInt8 &&
           packed.shape() == Tensor::Shape{rows, columns / 2} &&
           scale.dtype() == DataType::kFloat32 &&
           scale.shape() == Tensor::Shape{rows} &&
           weight_scale.dtype() == DataType::kFloat32 &&
           weight_scale.shape() == Tensor::Shape{columns} &&
           activation_scale.dtype() == DataType::kFloat32 &&
           activation_scale.shape() == Tensor::Shape{rows} &&
           accumulator.IsContiguous() && packed.IsContiguous() &&
           scale.IsContiguous() && weight_scale.IsContiguous() &&
           activation_scale.IsContiguous();
  }

  Operator(const Tensor accumulator, const Tensor weight_scale,
           const Tensor activation_scale, double clamp, Tensor packed,
           Tensor scale)
      : DequantSwigluQuantDense(accumulator, weight_scale, activation_scale,
                                clamp, packed, scale),
        packed_cache_(packed),
        scale_cache_(scale),
        input_cache_(accumulator),
        weight_cache_(weight_scale),
        activation_cache_(activation_scale),
        clamp_(clamp) {
    if (!supports(accumulator, weight_scale, activation_scale, clamp, packed,
                  scale)) {
      throw std::invalid_argument("unsupported dense dequantization operands");
    }
    auto* x = input_cache_.get(const_cast<void*>(accumulator.data()));
    auto* w = weight_cache_.get(const_cast<void*>(weight_scale.data()));
    auto* a = activation_cache_.get(const_cast<void*>(activation_scale.data()));
    auto* y = packed_cache_.get(packed.data());
    auto* s = scale_cache_.get(scale.data());
    ascend::CheckAcl(aclnnDequantSwigluQuantV2GetWorkspaceSize(
                         x, w, a, nullptr, nullptr, nullptr, nullptr, true,
                         quant_mode_, ACL_INT8, round_mode_, -1, 1, clamp_, 1.0,
                         0.0, y, s, &workspace_size_, &executor_),
                     "dense DequantSwigluQuant workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "dense DequantSwigluQuant repeatable executor");
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;
    packed_cache_.release();
    scale_cache_.release();
    input_cache_.release();
    weight_cache_.release();
    activation_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor accumulator, const Tensor weight_scale,
                  const Tensor activation_scale, double clamp, Tensor packed,
                  Tensor scale) const override {
    if (clamp != clamp_) {
      throw std::invalid_argument("dense DequantSwigluQuant changed its clamp");
    }
    auto* x = const_cast<void*>(accumulator.data());
    auto* w = const_cast<void*>(weight_scale.data());
    auto* a = const_cast<void*>(activation_scale.data());
    auto* y = packed.data();
    auto* s = scale.data();
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, 0, input_cache_.get(x), x),
        "dense DequantSwigluQuant input address");
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, 1, weight_cache_.get(w), w),
        "dense DequantSwigluQuant weight scale address");
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, 2, activation_cache_.get(a), a),
        "dense DequantSwigluQuant activation scale address");
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 0, packed_cache_.get(y), y),
        "dense DequantSwigluQuant packed address");
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 1, scale_cache_.get(s), s),
        "dense DequantSwigluQuant output scale address");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "dequant_swiglu_dense");
    ascend::CheckAcl(aclnnDequantSwigluQuantV2(arena.buf, workspace_size_,
                                               executor_, stream),
                     "dense DequantSwigluQuant execution");
  }

 private:
  mutable ascend::AclTensorCache packed_cache_;

  mutable ascend::AclTensorCache scale_cache_;

  mutable ascend::AclTensorCache input_cache_;

  mutable ascend::AclTensorCache weight_cache_;

  mutable ascend::AclTensorCache activation_cache_;

  char quant_mode_[8]{"dynamic"};

  char round_mode_[5]{"rint"};

  double clamp_;

  aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace infini::ops
