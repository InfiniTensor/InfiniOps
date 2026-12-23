#include "linked/torch/iluvatar/ops/indexer_k_quant_and_cache/vllm_iluvatar.h"

namespace pyinfer::perf {
void indexer_k_quant_and_cache(at::Tensor& k, at::Tensor& kv_cache,
                               at::Tensor& slot_mapping, long quant_block_size,
                               const std::string& scale_fmt);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarIndexerKQuantAndCache::Call(at::Tensor k, at::Tensor kv_cache,
                                             at::Tensor slot_mapping,
                                             int64_t quant_block_size,
                                             std::string scale_fmt) {
  pyinfer::perf::indexer_k_quant_and_cache(k, kv_cache, slot_mapping,
                                           quant_block_size, scale_fmt);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchIndexerKQuantAndCache<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarIndexerKQuantAndCache>;

}  // namespace infini::ops::linked::torch
