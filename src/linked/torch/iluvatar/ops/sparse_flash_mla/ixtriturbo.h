#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SPARSE_FLASH_MLA_IXTRITURBO_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_SPARSE_FLASH_MLA_IXTRITURBO_H_

#include <utility>

#include "linked/torch/ops/sparse_flash_mla.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct IxtRiturboSparseFlashMla : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor query, at::Tensor kv_cache, at::Tensor indices,
                   at::Tensor topk_lens, double scale,
                   std::optional<at::Tensor> attn_sink, at::Tensor output);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchSparseFlashMla<
    ::infini::ops::linked::torch::iluvatar::IxtRiturboSparseFlashMla>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<SparseFlashMla, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchSparseFlashMla<
          linked::torch::iluvatar::IxtRiturboSparseFlashMla> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchSparseFlashMla<
      linked::torch::iluvatar::IxtRiturboSparseFlashMla>::TorchSparseFlashMla;
  using linked::torch::TorchSparseFlashMla<
      linked::torch::iluvatar::IxtRiturboSparseFlashMla>::operator();
};

}  // namespace infini::ops

#endif
