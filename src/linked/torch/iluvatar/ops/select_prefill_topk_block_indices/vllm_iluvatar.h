#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SELECT_PREFILL_TOPK_BLOCK_INDICES_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SELECT_PREFILL_TOPK_BLOCK_INDICES_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/select_prefill_topk_block_indices.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarSelectPrefillTopkBlockIndices
    : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor logits, at::Tensor cu_seqlen_ks,
                   at::Tensor cu_seqlen_ke, at::Tensor topk_indices);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchSelectPrefillTopkBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarSelectPrefillTopkBlockIndices>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<SelectPrefillTopkBlockIndices, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchSelectPrefillTopkBlockIndices<
          linked::torch::iluvatar::VllmIluvatarSelectPrefillTopkBlockIndices> {
 public:
  using linked::torch::TorchSelectPrefillTopkBlockIndices<
      linked::torch::iluvatar::VllmIluvatarSelectPrefillTopkBlockIndices>::
      TorchSelectPrefillTopkBlockIndices;
  using linked::torch::TorchSelectPrefillTopkBlockIndices<
      linked::torch::iluvatar::VllmIluvatarSelectPrefillTopkBlockIndices>::
  operator();
};

}  // namespace infini::ops

#endif
