#include "linked/torch/iluvatar/ops/moe_sum_weighted/vllm_iluvatar.h"

namespace pyinfer::perf {
void moe_sum(at::Tensor& out, const at::Tensor& input,
             std::optional<at::Tensor> topk_weights,
             std::optional<at::Tensor> residual, double routed_scale,
             double residual_scale);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarMoeSumWeighted::Call(at::Tensor out, at::Tensor input,
                                      std::optional<at::Tensor> topk_weights,
                                      std::optional<at::Tensor> residual,
                                      double routed_scale,
                                      double residual_scale) {
  pyinfer::perf::moe_sum(out, input, topk_weights, residual, routed_scale,
                         residual_scale);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchMoeSumWeighted<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeSumWeighted>;

}  // namespace infini::ops::linked::torch
