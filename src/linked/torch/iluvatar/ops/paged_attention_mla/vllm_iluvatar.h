#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_PAGED_ATTENTION_MLA_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_PAGED_ATTENTION_MLA_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/paged_attention_mla.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarPagedAttentionMla : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor output, at::Tensor query, at::Tensor kv_cache,
                   double scale, at::Tensor block_tables,
                   at::Tensor context_lens, int64_t max_context_len,
                   at::Tensor softmax_lse);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchPagedAttentionMla<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarPagedAttentionMla>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<PagedAttentionMla, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchPagedAttentionMla<
          linked::torch::iluvatar::VllmIluvatarPagedAttentionMla> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchPagedAttentionMla<
      linked::torch::iluvatar::VllmIluvatarPagedAttentionMla>::
      TorchPagedAttentionMla;
  using linked::torch::TorchPagedAttentionMla<
      linked::torch::iluvatar::VllmIluvatarPagedAttentionMla>::operator();
};

}  // namespace infini::ops

#endif
