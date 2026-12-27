#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MAP_PREFILL_REQUEST_BLOCK_INDICES_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MAP_PREFILL_REQUEST_BLOCK_INDICES_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/map_prefill_request_block_indices.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarMapPrefillRequestBlockIndices
    : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor req_id, at::Tensor block_table,
                   at::Tensor token_indices, int64_t block_size,
                   bool has_prefill_workspace,
                   std::optional<at::Tensor> prefill_workspace_request_ids,
                   std::optional<at::Tensor> prefill_workspace_starts,
                   at::Tensor output);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchMapPrefillRequestBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarMapPrefillRequestBlockIndices>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<MapPrefillRequestBlockIndices, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchMapPrefillRequestBlockIndices<
          linked::torch::iluvatar::VllmIluvatarMapPrefillRequestBlockIndices> {
 public:
  using linked::torch::TorchMapPrefillRequestBlockIndices<
      linked::torch::iluvatar::VllmIluvatarMapPrefillRequestBlockIndices>::
      TorchMapPrefillRequestBlockIndices;
  using linked::torch::TorchMapPrefillRequestBlockIndices<
      linked::torch::iluvatar::VllmIluvatarMapPrefillRequestBlockIndices>::
  operator();
};

}  // namespace infini::ops

#endif
