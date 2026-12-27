#include "linked/torch/iluvatar/ops/per_token_quant_int8/vllm_iluvatar.h"

namespace pyinfer::perf {
void dynamic_scaled_int8_quant(at::Tensor& out, at::Tensor& scale,
                               const at::Tensor& input);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarPerTokenQuantInt8::Call(at::Tensor out, at::Tensor scale,
                                         at::Tensor input) {
  pyinfer::perf::dynamic_scaled_int8_quant(out, scale, input);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchPerTokenQuantInt8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarPerTokenQuantInt8>;

}  // namespace infini::ops::linked::torch
