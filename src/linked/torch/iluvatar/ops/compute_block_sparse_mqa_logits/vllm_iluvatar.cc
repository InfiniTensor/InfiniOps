#include "linked/torch/iluvatar/ops/compute_block_sparse_mqa_logits/vllm_iluvatar.h"

namespace pyinfer::cuinfer {
void compute_block_sparse_mqa_logits(
    const at::Tensor& q, const at::Tensor& kv_cache,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
    const at::Tensor& block_table, const at::Tensor& weights,
    at::Tensor& logits, long max_q_len, long max_kv_len, long max_context_len);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarComputeBlockSparseMqaLogits::Call(
    at::Tensor q, at::Tensor kv_cache, at::Tensor cu_seqlens_q,
    at::Tensor cu_seqlens_kv, at::Tensor block_table, at::Tensor weights,
    int64_t max_q_len, int64_t max_kv_len, int64_t max_context_len,
    at::Tensor logits) {
  pyinfer::cuinfer::compute_block_sparse_mqa_logits(
      q, kv_cache, cu_seqlens_q, cu_seqlens_kv, block_table, weights, logits,
      max_q_len, max_kv_len, max_context_len);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchComputeBlockSparseMqaLogits<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarComputeBlockSparseMqaLogits>;

}  // namespace infini::ops::linked::torch
