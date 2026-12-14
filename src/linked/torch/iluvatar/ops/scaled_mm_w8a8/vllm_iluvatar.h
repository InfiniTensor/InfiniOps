#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W8A8_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W8A8_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/scaled_mm_w8a8.h"
#include "native/cuda/iluvatar/ops/scaled_mm_w8a8/kernel.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarScaledMmW8a8 : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor a, at::Tensor b,
                   at::Tensor a_scales, at::Tensor b_scales,
                   std::optional<at::Tensor> bias, bool trans_weight);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchScaledMmW8a8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarScaledMmW8a8>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<ScaledMmW8a8, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchScaledMmW8a8<
          linked::torch::iluvatar::VllmIluvatarScaledMmW8a8> {
 public:
  using linked::torch::TorchScaledMmW8a8<
      linked::torch::iluvatar::VllmIluvatarScaledMmW8a8>::TorchScaledMmW8a8;
  using linked::torch::TorchScaledMmW8a8<
      linked::torch::iluvatar::VllmIluvatarScaledMmW8a8>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SCALED_MM_W8A8_VLLM_ILUVATAR_H_
