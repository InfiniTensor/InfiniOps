#include "linked/torch/iluvatar/ops/silu_and_mul_quant/vllm_iluvatar.h"

namespace pyinfer::perf {
void silu_and_mul_quant(at::Tensor& out, std::optional<at::Tensor> out_scale,
                        const at::Tensor& input, long format);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarSiluAndMulQuant::Call(at::Tensor out,
                                       std::optional<at::Tensor> out_scale,
                                       at::Tensor input, int64_t format) {
  pyinfer::perf::silu_and_mul_quant(out, out_scale, input, format);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchSiluAndMulQuant<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarSiluAndMulQuant>;

}  // namespace infini::ops::linked::torch
