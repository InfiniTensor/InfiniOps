#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/fused_add_rms_norm.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarFusedAddRmsNorm : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor input, at::Tensor residual, at::Tensor weight,
                   float epsilon);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchFusedAddRmsNorm<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarFusedAddRmsNorm>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchFusedAddRmsNorm<
          linked::torch::iluvatar::VllmIluvatarFusedAddRmsNorm> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchFusedAddRmsNorm<
      linked::torch::iluvatar::VllmIluvatarFusedAddRmsNorm>::
      TorchFusedAddRmsNorm;
  using linked::torch::TorchFusedAddRmsNorm<
      linked::torch::iluvatar::VllmIluvatarFusedAddRmsNorm>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_VLLM_ILUVATAR_H_
