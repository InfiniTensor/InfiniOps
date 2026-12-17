#ifndef INFINI_OPS_ASCEND_DEQUANT_SWIGLU_QUANT_KERNEL_H_
#define INFINI_OPS_ASCEND_DEQUANT_SWIGLU_QUANT_KERNEL_H_

#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_dequant_swiglu_quant_v2.h"
#include "base/dequant_swiglu_quant.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/optional_tensor_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<DequantSwigluQuant, Device::Type::kAscend, 0>
    : public DequantSwigluQuant {
 public:
  static bool supports(const Tensor x, const Tensor weight_scale,
                       const Tensor activation_scale,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> quant_scale,
                       const std::optional<Tensor> quant_offset,
                       const Tensor group_index, bool activate_left,
                       std::string quant_mode, int64_t swiglu_mode,
                       double clamp_limit, Tensor out, Tensor out_scale) {
    for (const auto* t : {&bias, &quant_scale, &quant_offset}) {
      if (*t && ((*t)->device() != x.device() || !(*t)->IsContiguous()))
        return false;
    }
    return (quant_mode == "dynamic" ||
            (quant_mode == "static" && quant_scale && quant_scale->numel())) &&
           (swiglu_mode == 0 || swiglu_mode == 1) &&
           x.device().type() == Device::Type::kAscend &&
           x.dtype() == DataType::kInt32 && x.ndim() == 2 && x.IsContiguous() &&
           weight_scale.device() == x.device() &&
           weight_scale.dtype() == DataType::kFloat32 &&
           weight_scale.IsContiguous() &&
           activation_scale.device() == x.device() &&
           activation_scale.dtype() == DataType::kFloat32 &&
           activation_scale.IsContiguous() &&
           group_index.device() == x.device() &&
           group_index.dtype() == DataType::kInt64 &&
           group_index.IsContiguous() && out.device() == x.device() &&
           out.dtype() == DataType::kInt8 && out.IsContiguous() &&
           out_scale.device() == x.device() &&
           out_scale.dtype() == DataType::kFloat32 && out_scale.IsContiguous();
  }

  Operator(const Tensor x, const Tensor weight_scale,
           const Tensor activation_scale, const std::optional<Tensor> bias,
           const std::optional<Tensor> quant_scale,
           const std::optional<Tensor> quant_offset, const Tensor group_index,
           bool activate_left, std::string quant_mode, int64_t swiglu_mode,
           double clamp_limit, Tensor out, Tensor out_scale)
      : DequantSwigluQuant(x, weight_scale, activation_scale, bias, quant_scale,
                           quant_offset, group_index, activate_left, quant_mode,
                           swiglu_mode, clamp_limit, out, out_scale),
        out_cache_(out),
        out_scale_cache_(out_scale),
        x_cache_(x),
        weight_scale_cache_(weight_scale),
        activation_scale_cache_(activation_scale),
        group_index_cache_(group_index),
        bias_(bias),
        quant_scale_(quant_scale),
        quant_offset_(quant_offset) {
    if (!supports(x, weight_scale, activation_scale, bias, quant_scale,
                  quant_offset, group_index, activate_left, quant_mode,
                  swiglu_mode, clamp_limit, out, out_scale)) {
      throw std::invalid_argument(
          "unsupported Ascend DequantSwigluQuant operands");
    }
    t_out_ = out_cache_.get(out.data());
    t_out_scale_ = out_scale_cache_.get(out_scale.data());
    t_x_ = x_cache_.get(const_cast<void*>(x.data()));
    t_weight_scale_ =
        weight_scale_cache_.get(const_cast<void*>(weight_scale.data()));
    t_activation_scale_ =
        activation_scale_cache_.get(const_cast<void*>(activation_scale.data()));
    t_group_index_ =
        group_index_cache_.get(const_cast<void*>(group_index.data()));
    quant_mode_ = quant_mode;
    ascend::CheckAcl(
        aclnnDequantSwigluQuantV2GetWorkspaceSize(
            t_x_, t_weight_scale_, t_activation_scale_, bias_.get(),
            quant_scale_.get(), quant_offset_.get(), t_group_index_,
            activate_left, quant_mode_.data(), ACL_INT8, round_mode_, -1,
            swiglu_mode, clamp_limit, 1.0, 0.0, t_out_, t_out_scale_,
            &workspace_size_, &executor_),
        "DequantSwigluQuant workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "DequantSwigluQuant repeatable executor");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    out_cache_.release();
    out_scale_cache_.release();
    x_cache_.release();
    weight_scale_cache_.release();
    activation_scale_cache_.release();
    group_index_cache_.release();
    bias_.release();
    quant_scale_.release();
    quant_offset_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(
      const Tensor x, const Tensor weight_scale, const Tensor activation_scale,
      const std::optional<Tensor> bias, const std::optional<Tensor> quant_scale,
      const std::optional<Tensor> quant_offset, const Tensor group_index,
      bool activate_left, std::string quant_mode, int64_t swiglu_mode,
      double clamp_limit, Tensor out, Tensor out_scale) const override {
    bias_.BindInput(executor_, 3, bias);
    quant_scale_.BindInput(executor_, 4, quant_scale);
    quant_offset_.BindInput(executor_, 5, quant_offset);
    auto stream = static_cast<aclrtStream>(stream_);
    auto* t_out = out_cache_.get(out.data());
    auto* t_out_scale = out_scale_cache_.get(out_scale.data());
    auto* t_x = x_cache_.get(const_cast<void*>(x.data()));
    auto* t_weight_scale =
        weight_scale_cache_.get(const_cast<void*>(weight_scale.data()));
    auto* t_activation_scale =
        activation_scale_cache_.get(const_cast<void*>(activation_scale.data()));
    auto* t_group_index =
        group_index_cache_.get(const_cast<void*>(group_index.data()));
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 0, t_x, const_cast<void*>(x.data())),
        "DequantSwigluQuant x address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 1, t_weight_scale,
                              const_cast<void*>(weight_scale.data())),
        "DequantSwigluQuant weight address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 2, t_activation_scale,
                              const_cast<void*>(activation_scale.data())),
        "DequantSwigluQuant activation address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 6, t_group_index,
                              const_cast<void*>(group_index.data())),
        "DequantSwigluQuant group address update");
    ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                     "DequantSwigluQuant output address update");
    ascend::CheckAcl(
        aclSetOutputTensorAddr(executor_, 1, t_out_scale, out_scale.data()),
        "DequantSwigluQuant scale address update");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "dequant_swiglu_quant");
    ascend::CheckAcl(aclnnDequantSwigluQuantV2(arena.buf, workspace_size_,
                                               executor_, stream),
                     "DequantSwigluQuant execution");
  }

 private:
  std::string quant_mode_;

  char round_mode_[5]{"rint"};

  mutable ascend::AclTensorCache out_cache_;

  mutable ascend::AclTensorCache out_scale_cache_;

  mutable ascend::AclTensorCache x_cache_;

  mutable ascend::AclTensorCache weight_scale_cache_;

  mutable ascend::AclTensorCache activation_scale_cache_;

  mutable ascend::AclTensorCache group_index_cache_;

  ascend::OptionalTensor bias_;

  ascend::OptionalTensor quant_scale_;

  ascend::OptionalTensor quant_offset_;

  aclTensor* t_out_{nullptr};

  aclTensor* t_out_scale_{nullptr};

  aclTensor* t_x_{nullptr};

  aclTensor* t_weight_scale_{nullptr};

  aclTensor* t_activation_scale_{nullptr};

  aclTensor* t_group_index_{nullptr};

  mutable aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
