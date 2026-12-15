#include "linked/torch/iluvatar/ops/topk_indices_context_lens/ixtriturbo.h"

namespace pyinfer::perf {
void topk_indices_context_lens(at::Tensor& topk_lens,
                               const at::Tensor& indices);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void IxtRiturboTopkIndicesContextLens::Call(at::Tensor indices,
                                            at::Tensor topk_lens) {
  pyinfer::perf::topk_indices_context_lens(topk_lens, indices);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchTopkIndicesContextLens<
    ::infini::ops::linked::torch::iluvatar::IxtRiturboTopkIndicesContextLens>;

}  // namespace infini::ops::linked::torch
