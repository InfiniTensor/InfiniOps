#include "linked/torch/iluvatar/ops/scaled_mm_w8a8/vllm_iluvatar.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace pyinfer::cuinfer {
void scaled_mm(at::Tensor& out, const at::Tensor& a, const at::Tensor& b,
               const at::Tensor& a_scales, const at::Tensor& b_scales,
               const std::optional<at::Tensor>& bias, bool trans_weight);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarScaledMmW8a8::Call(at::Tensor out, at::Tensor a, at::Tensor b,
                                    at::Tensor a_scales, at::Tensor b_scales,
                                    std::optional<at::Tensor> bias,
                                    bool trans_weight) {
  pyinfer::cuinfer::scaled_mm(out, a, b, a_scales, b_scales, bias,
                              trans_weight);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchScaledMmW8a8<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarScaledMmW8a8>;

}  // namespace infini::ops::linked::torch
