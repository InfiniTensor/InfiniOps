#include "linked/torch/iluvatar/ops/fused_deepseek_v2_indexer_postprocess/vllm_iluvatar.h"

namespace pyinfer::perf {
void fused_deepseek_v2_indexer_postprocess(
    at::Tensor& q_out, at::Tensor& k_out, at::Tensor& weights_out,
    at::Tensor& kv_cache, const at::Tensor& slot_mapping, const at::Tensor& q,
    const at::Tensor& kw, const at::Tensor& norm_weight,
    const at::Tensor& norm_bias, const at::Tensor& positions,
    const at::Tensor& cos_sin_cache, long num_cache_tokens, bool is_neox,
    double eps, double weights_scale);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarFusedDeepseekV2IndexerPostprocess::Call(
    at::Tensor q, at::Tensor kw, at::Tensor norm_weight, at::Tensor norm_bias,
    at::Tensor positions, at::Tensor cos_sin_cache, int64_t num_cache_tokens,
    bool is_neox, double eps, double weights_scale, at::Tensor slot_mapping,
    at::Tensor q_out, at::Tensor k_out, at::Tensor weights_out,
    at::Tensor kv_cache) {
  pyinfer::perf::fused_deepseek_v2_indexer_postprocess(
      q_out, k_out, weights_out, kv_cache, slot_mapping, q, kw, norm_weight,
      norm_bias, positions, cos_sin_cache, num_cache_tokens, is_neox, eps,
      weights_scale);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchFusedDeepseekV2IndexerPostprocess<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarFusedDeepseekV2IndexerPostprocess>;

}  // namespace infini::ops::linked::torch
