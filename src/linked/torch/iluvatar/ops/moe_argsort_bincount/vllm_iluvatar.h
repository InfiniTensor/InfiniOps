#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_ARGSORT_BINCOUNT_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_ARGSORT_BINCOUNT_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/moe_argsort_bincount.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarMoeArgsortBincount : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor topk_ids, at::Tensor tokens_per_experts,
                   at::Tensor sorted_indices, at::Tensor inv_pos,
                   int64_t num_experts);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchMoeArgsortBincount<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeArgsortBincount>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<MoeArgsortBincount, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchMoeArgsortBincount<
          linked::torch::iluvatar::VllmIluvatarMoeArgsortBincount> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchMoeArgsortBincount<
      linked::torch::iluvatar::VllmIluvatarMoeArgsortBincount>::
      TorchMoeArgsortBincount;
  using linked::torch::TorchMoeArgsortBincount<
      linked::torch::iluvatar::VllmIluvatarMoeArgsortBincount>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MOE_ARGSORT_BINCOUNT_VLLM_ILUVATAR_H_
