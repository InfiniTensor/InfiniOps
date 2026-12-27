#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W4A8_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W4A8_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/scaled_mm_w4a8.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarScaledMmW4a8 : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor a, at::Tensor b,
                   at::Tensor a_scales, at::Tensor b_scales,
                   std::optional<at::Tensor> bias, bool trans_weight);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchScaledMmW4a8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarScaledMmW4a8>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<ScaledMmW4a8, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchScaledMmW4a8<
          linked::torch::iluvatar::VllmIluvatarScaledMmW4a8> {
 public:
  using linked::torch::TorchScaledMmW4a8<
      linked::torch::iluvatar::VllmIluvatarScaledMmW4a8>::TorchScaledMmW4a8;
  using linked::torch::TorchScaledMmW4a8<
      linked::torch::iluvatar::VllmIluvatarScaledMmW4a8>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W4A8_VLLM_ILUVATAR_H_
