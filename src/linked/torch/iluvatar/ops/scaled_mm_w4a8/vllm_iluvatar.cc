#include "linked/torch/iluvatar/ops/scaled_mm_w4a8/vllm_iluvatar.h"

namespace pyinfer::cuinfer {
void scaled_mm_w4a8(at::Tensor& out, const at::Tensor& a, const at::Tensor& b,
                    const at::Tensor& a_scales, const at::Tensor& b_scales,
                    const std::optional<at::Tensor>& bias, bool trans_weight);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarScaledMmW4a8::Call(at::Tensor out, at::Tensor a, at::Tensor b,
                                    at::Tensor a_scales, at::Tensor b_scales,
                                    std::optional<at::Tensor> bias,
                                    bool trans_weight) {
  pyinfer::cuinfer::scaled_mm_w4a8(out, a, b, a_scales, b_scales, bias,
                                   trans_weight);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchScaledMmW4a8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarScaledMmW4a8>;

}  // namespace infini::ops::linked::torch
