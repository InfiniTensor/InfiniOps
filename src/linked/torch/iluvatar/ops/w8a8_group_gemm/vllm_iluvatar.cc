#include "linked/torch/iluvatar/ops/w8a8_group_gemm/vllm_iluvatar.h"

namespace pyinfer::cuinfer {
void w8a8_group_gemm(at::Tensor& out, const at::Tensor& input,
                     const at::Tensor& weight, const at::Tensor& input_scale,
                     const at::Tensor& weight_scale,
                     const at::Tensor& tokens_per_experts,
                     const std::optional<at::Tensor>& sorted_token_ids,
                     const std::optional<at::Tensor>& bias, bool trans_weight,
                     bool is_decode);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarW8a8GroupGemm::Call(at::Tensor out, at::Tensor input,
                                     at::Tensor weight, at::Tensor input_scale,
                                     at::Tensor weight_scale,
                                     at::Tensor tokens_per_experts,
                                     std::optional<at::Tensor> sorted_token_ids,
                                     std::optional<at::Tensor> bias,
                                     bool trans_weight, bool is_decode) {
  pyinfer::cuinfer::w8a8_group_gemm(
      out, input, weight, input_scale, weight_scale, tokens_per_experts,
      sorted_token_ids, bias, trans_weight, is_decode);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchW8a8GroupGemm<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarW8a8GroupGemm>;

}  // namespace infini::ops::linked::torch
