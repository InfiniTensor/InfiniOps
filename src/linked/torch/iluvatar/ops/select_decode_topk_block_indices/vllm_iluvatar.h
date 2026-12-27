#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SELECT_DECODE_TOPK_BLOCK_INDICES_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SELECT_DECODE_TOPK_BLOCK_INDICES_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/select_decode_topk_block_indices.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarSelectDecodeTopkBlockIndices : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor logits, at::Tensor seq_lens,
                   at::Tensor topk_indices);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchSelectDecodeTopkBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarSelectDecodeTopkBlockIndices>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<SelectDecodeTopkBlockIndices, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchSelectDecodeTopkBlockIndices<
          linked::torch::iluvatar::VllmIluvatarSelectDecodeTopkBlockIndices> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchSelectDecodeTopkBlockIndices<
      linked::torch::iluvatar::VllmIluvatarSelectDecodeTopkBlockIndices>::
      TorchSelectDecodeTopkBlockIndices;
  using linked::torch::TorchSelectDecodeTopkBlockIndices<
      linked::torch::iluvatar::VllmIluvatarSelectDecodeTopkBlockIndices>::
  operator();
};

}  // namespace infini::ops

#endif
