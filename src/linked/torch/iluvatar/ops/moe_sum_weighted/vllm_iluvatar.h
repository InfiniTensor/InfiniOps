#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_SUM_WEIGHTED_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_SUM_WEIGHTED_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/moe_sum_weighted.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarMoeSumWeighted : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor input,
                   std::optional<at::Tensor> topk_weights,
                   std::optional<at::Tensor> residual, double routed_scale,
                   double residual_scale);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchMoeSumWeighted<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeSumWeighted>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<MoeSumWeighted, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchMoeSumWeighted<
          linked::torch::iluvatar::VllmIluvatarMoeSumWeighted> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchMoeSumWeighted<
      linked::torch::iluvatar::VllmIluvatarMoeSumWeighted>::TorchMoeSumWeighted;
  using linked::torch::TorchMoeSumWeighted<
      linked::torch::iluvatar::VllmIluvatarMoeSumWeighted>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_SUM_WEIGHTED_VLLM_ILUVATAR_H_
