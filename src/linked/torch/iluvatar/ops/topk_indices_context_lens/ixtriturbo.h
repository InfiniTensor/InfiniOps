#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_TOPK_INDICES_CONTEXT_LENS_IXTRITURBO_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_TOPK_INDICES_CONTEXT_LENS_IXTRITURBO_H_

#include <utility>

#include "linked/torch/ops/topk_indices_context_lens.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct IxtRiturboTopkIndicesContextLens : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor indices, at::Tensor topk_lens);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchTopkIndicesContextLens<
    ::infini::ops::linked::torch::iluvatar::IxtRiturboTopkIndicesContextLens>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<TopkIndicesContextLens, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchTopkIndicesContextLens<
          linked::torch::iluvatar::IxtRiturboTopkIndicesContextLens> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchTopkIndicesContextLens<
      linked::torch::iluvatar::IxtRiturboTopkIndicesContextLens>::
      TorchTopkIndicesContextLens;
  using linked::torch::TorchTopkIndicesContextLens<
      linked::torch::iluvatar::IxtRiturboTopkIndicesContextLens>::operator();
};

}  // namespace infini::ops

#endif
