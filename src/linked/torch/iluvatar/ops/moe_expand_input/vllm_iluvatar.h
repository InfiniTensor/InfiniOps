#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_EXPAND_INPUT_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_EXPAND_INPUT_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/moe_expand_input.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarMoeExpandInput : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor expand_states,
                   std::optional<at::Tensor> expand_scales,
                   at::Tensor hidden_states, at::Tensor inv_pos, int64_t top_k,
                   int64_t group_size, int64_t format);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchMoeExpandInput<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeExpandInput>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<MoeExpandInput, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchMoeExpandInput<
          linked::torch::iluvatar::VllmIluvatarMoeExpandInput> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchMoeExpandInput<
      linked::torch::iluvatar::VllmIluvatarMoeExpandInput>::TorchMoeExpandInput;
  using linked::torch::TorchMoeExpandInput<
      linked::torch::iluvatar::VllmIluvatarMoeExpandInput>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_EXPAND_INPUT_VLLM_ILUVATAR_H_
