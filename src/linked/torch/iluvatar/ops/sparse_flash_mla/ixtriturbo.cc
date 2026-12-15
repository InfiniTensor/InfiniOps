#include "linked/torch/iluvatar/ops/sparse_flash_mla/ixtriturbo.h"

namespace pyinfer::perf {
void flash_mla_sparse_v2(at::Tensor& output, at::Tensor& query,
                         at::Tensor& kv_cache, at::Tensor& indices,
                         at::Tensor& topk_lens, float scale,
                         const std::optional<at::Tensor>& attn_sink);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void IxtRiturboSparseFlashMla::Call(at::Tensor query, at::Tensor kv_cache,
                                    at::Tensor indices, at::Tensor topk_lens,
                                    double scale,
                                    std::optional<at::Tensor> attn_sink,
                                    at::Tensor output) {
  pyinfer::perf::flash_mla_sparse_v2(output, query, kv_cache, indices,
                                     topk_lens, static_cast<float>(scale),
                                     attn_sink);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchSparseFlashMla<
    ::infini::ops::linked::torch::iluvatar::IxtRiturboSparseFlashMla>;

}  // namespace infini::ops::linked::torch
