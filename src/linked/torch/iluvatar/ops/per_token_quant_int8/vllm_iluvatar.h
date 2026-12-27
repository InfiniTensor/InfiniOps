#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_PER_TOKEN_QUANT_INT8_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_PER_TOKEN_QUANT_INT8_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/per_token_quant_int8.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarPerTokenQuantInt8 : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, at::Tensor scale, at::Tensor input);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchPerTokenQuantInt8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarPerTokenQuantInt8>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<PerTokenQuantInt8, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchPerTokenQuantInt8<
          linked::torch::iluvatar::VllmIluvatarPerTokenQuantInt8> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchPerTokenQuantInt8<
      linked::torch::iluvatar::VllmIluvatarPerTokenQuantInt8>::
      TorchPerTokenQuantInt8;
  using linked::torch::TorchPerTokenQuantInt8<
      linked::torch::iluvatar::VllmIluvatarPerTokenQuantInt8>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_PER_TOKEN_QUANT_INT8_VLLM_ILUVATAR_H_
