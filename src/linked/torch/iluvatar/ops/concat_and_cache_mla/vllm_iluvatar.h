#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_CONCAT_AND_CACHE_MLA_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_CONCAT_AND_CACHE_MLA_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/concat_and_cache_mla.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarConcatAndCacheMla : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor kv_c, at::Tensor k_pe, at::Tensor kv_cache,
                   at::Tensor slot_mapping, std::string kv_cache_dtype,
                   at::Tensor scale);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchConcatAndCacheMla<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarConcatAndCacheMla>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<ConcatAndCacheMla, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchConcatAndCacheMla<
          linked::torch::iluvatar::VllmIluvatarConcatAndCacheMla> {
 public:
  using linked::torch::TorchConcatAndCacheMla<
      linked::torch::iluvatar::VllmIluvatarConcatAndCacheMla>::
      TorchConcatAndCacheMla;
  using linked::torch::TorchConcatAndCacheMla<
      linked::torch::iluvatar::VllmIluvatarConcatAndCacheMla>::operator();
};

}  // namespace infini::ops

#endif
