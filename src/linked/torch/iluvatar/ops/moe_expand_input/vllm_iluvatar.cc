#include "linked/torch/iluvatar/ops/moe_expand_input/vllm_iluvatar.h"

namespace pyinfer::perf {
void expand_moe_input_with_inv_pos(at::Tensor& expand_states,
                                   std::optional<at::Tensor> expand_scales,
                                   const at::Tensor& hidden_states,
                                   const at::Tensor& inv_pos, long top_k,
                                   long group_size, long format);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarMoeExpandInput::Call(at::Tensor expand_states,
                                      std::optional<at::Tensor> expand_scales,
                                      at::Tensor hidden_states,
                                      at::Tensor inv_pos, int64_t top_k,
                                      int64_t group_size, int64_t format) {
  pyinfer::perf::expand_moe_input_with_inv_pos(expand_states, expand_scales,
                                               hidden_states, inv_pos, top_k,
                                               group_size, format);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchMoeExpandInput<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarMoeExpandInput>;

}  // namespace infini::ops::linked::torch
