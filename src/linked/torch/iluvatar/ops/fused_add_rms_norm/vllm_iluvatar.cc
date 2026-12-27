#include "linked/torch/iluvatar/ops/fused_add_rms_norm/vllm_iluvatar.h"

namespace pyinfer::perf {
void fused_add_rms_norm(at::Tensor&, at::Tensor&, at::Tensor&, float);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarFusedAddRmsNorm::Call(at::Tensor input, at::Tensor residual,
                                       at::Tensor weight, float epsilon) {
  pyinfer::perf::fused_add_rms_norm(input, residual, weight, epsilon);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchFusedAddRmsNorm<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarFusedAddRmsNorm>;

}  // namespace infini::ops::linked::torch
