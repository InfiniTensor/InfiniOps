#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W4A8_GROUP_GEMM_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W4A8_GROUP_GEMM_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/w4a8_group_gemm.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarW4a8GroupGemm : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor input, at::Tensor weight,
                   at::Tensor input_scale, at::Tensor weight_scale,
                   at::Tensor tokens_per_experts,
                   std::optional<at::Tensor> sorted_token_ids,
                   std::optional<at::Tensor> bias, bool trans_weight,
                   bool is_decode);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchW4a8GroupGemm<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarW4a8GroupGemm>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<W4a8GroupGemm, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchW4a8GroupGemm<
          linked::torch::iluvatar::VllmIluvatarW4a8GroupGemm> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchW4a8GroupGemm<
      linked::torch::iluvatar::VllmIluvatarW4a8GroupGemm>::TorchW4a8GroupGemm;
  using linked::torch::TorchW4a8GroupGemm<
      linked::torch::iluvatar::VllmIluvatarW4a8GroupGemm>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_W4A8_GROUP_GEMM_VLLM_ILUVATAR_H_
