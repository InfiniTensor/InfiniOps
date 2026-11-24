#include "linked/torch/iluvatar/ops/paged_attention_mla/vllm_iluvatar.h"

namespace pyinfer::cuinfer {
void vllm_paged_attention_mla(at::Tensor& out, at::Tensor& query, at::Tensor& kv_cache, double scale, at::Tensor& block_tables, at::Tensor& context_lens, long max_context_len, bool use_cuda_graph, at::Tensor& softmax_lse);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarPagedAttentionMla::Call(at::Tensor query, at::Tensor kv_cache, double scale, at::Tensor block_tables, at::Tensor context_lens, int64_t max_context_len, bool use_cuda_graph, at::Tensor softmax_lse, at::Tensor out) {
  pyinfer::cuinfer::vllm_paged_attention_mla(out, query, kv_cache, scale, block_tables, context_lens, max_context_len, use_cuda_graph, softmax_lse);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchPagedAttentionMla<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarPagedAttentionMla>;

}  // namespace infini::ops::linked::torch
