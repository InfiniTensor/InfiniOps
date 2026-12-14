#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W8A8_GROUP_GEMM_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W8A8_GROUP_GEMM_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/w8a8_group_gemm.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarW8a8GroupGemm : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor input, at::Tensor weight,
                   at::Tensor input_scale, at::Tensor weight_scale,
                   at::Tensor tokens_per_experts,
                   std::optional<at::Tensor> sorted_token_ids,
                   std::optional<at::Tensor> bias, bool trans_weight,
                   bool is_decode);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchW8a8GroupGemm<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarW8a8GroupGemm>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<W8a8GroupGemm, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchW8a8GroupGemm<
          linked::torch::iluvatar::VllmIluvatarW8a8GroupGemm> {
 public:
  using linked::torch::TorchW8a8GroupGemm<
      linked::torch::iluvatar::VllmIluvatarW8a8GroupGemm>::TorchW8a8GroupGemm;
  using linked::torch::TorchW8a8GroupGemm<
      linked::torch::iluvatar::VllmIluvatarW8a8GroupGemm>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W8A8_GROUP_GEMM_VLLM_ILUVATAR_H_
