#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SILU_AND_MUL_QUANT_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SILU_AND_MUL_QUANT_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/silu_and_mul_quant.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarSiluAndMulQuant : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor out, std::optional<at::Tensor> out_scale,
                   at::Tensor input, int64_t format);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchSiluAndMulQuant<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarSiluAndMulQuant>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<SiluAndMulQuant, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchSiluAndMulQuant<
          linked::torch::iluvatar::VllmIluvatarSiluAndMulQuant> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchSiluAndMulQuant<
      linked::torch::iluvatar::VllmIluvatarSiluAndMulQuant>::
      TorchSiluAndMulQuant;
  using linked::torch::TorchSiluAndMulQuant<
      linked::torch::iluvatar::VllmIluvatarSiluAndMulQuant>::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SILU_AND_MUL_QUANT_VLLM_ILUVATAR_H_
