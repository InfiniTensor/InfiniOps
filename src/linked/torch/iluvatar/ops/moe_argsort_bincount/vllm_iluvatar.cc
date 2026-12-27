#include "linked/torch/iluvatar/ops/moe_argsort_bincount/vllm_iluvatar.h"

namespace pyinfer::perf {
void argsort_bincount_with_inv_pos(const at::Tensor& topk_ids,
                                   at::Tensor& tokens_per_experts,
                                   at::Tensor& sorted_indices,
                                   at::Tensor& inv_pos, long num_experts);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarMoeArgsortBincount::Call(at::Tensor topk_ids,
                                          at::Tensor tokens_per_experts,
                                          at::Tensor sorted_indices,
                                          at::Tensor inv_pos,
                                          int64_t num_experts) {
  pyinfer::perf::argsort_bincount_with_inv_pos(
      topk_ids, tokens_per_experts, sorted_indices, inv_pos, num_experts);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchMoeArgsortBincount<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeArgsortBincount>;

}  // namespace infini::ops::linked::torch
