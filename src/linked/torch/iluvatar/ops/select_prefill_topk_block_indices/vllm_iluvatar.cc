#include "linked/torch/iluvatar/ops/select_prefill_topk_block_indices/vllm_iluvatar.h"

namespace pyinfer::perf {
void select_prefill_topk_block_indices(const at::Tensor& logits,
                                       const at::Tensor& cu_seqlen_ks,
                                       const at::Tensor& cu_seqlen_ke,
                                       at::Tensor& topk_indices);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarSelectPrefillTopkBlockIndices::Call(at::Tensor logits,
                                                     at::Tensor cu_seqlen_ks,
                                                     at::Tensor cu_seqlen_ke,
                                                     at::Tensor topk_indices) {
  pyinfer::perf::select_prefill_topk_block_indices(logits, cu_seqlen_ks,
                                                   cu_seqlen_ke, topk_indices);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchSelectPrefillTopkBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarSelectPrefillTopkBlockIndices>;

}  // namespace infini::ops::linked::torch
