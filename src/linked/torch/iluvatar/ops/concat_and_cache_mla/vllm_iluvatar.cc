#include "linked/torch/iluvatar/ops/concat_and_cache_mla/vllm_iluvatar.h"

namespace pyinfer::perf {
void concat_and_cache_mla(at::Tensor& kv_c, at::Tensor& k_pe,
                          at::Tensor& kv_cache, at::Tensor& slot_mapping,
                          const std::string& kv_cache_dtype, at::Tensor& scale);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarConcatAndCacheMla::Call(at::Tensor kv_c, at::Tensor k_pe,
                                         at::Tensor kv_cache,
                                         at::Tensor slot_mapping,
                                         std::string kv_cache_dtype,
                                         at::Tensor scale) {
  pyinfer::perf::concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping,
                                      kv_cache_dtype, scale);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchConcatAndCacheMla<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarConcatAndCacheMla>;

}  // namespace infini::ops::linked::torch
