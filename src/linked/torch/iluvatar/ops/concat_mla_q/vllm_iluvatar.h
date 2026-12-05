#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_CONCAT_MLA_Q_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_CONCAT_MLA_Q_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/concat_mla_q.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarConcatMlaQ : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor ql_nope, at::Tensor q_pe, at::Tensor q_out);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchConcatMlaQ<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarConcatMlaQ>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<ConcatMlaQ, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchConcatMlaQ<
          linked::torch::iluvatar::VllmIluvatarConcatMlaQ> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchConcatMlaQ<
      linked::torch::iluvatar::VllmIluvatarConcatMlaQ>::TorchConcatMlaQ;
  using linked::torch::TorchConcatMlaQ<
      linked::torch::iluvatar::VllmIluvatarConcatMlaQ>::operator();
};

}  // namespace infini::ops

#endif
