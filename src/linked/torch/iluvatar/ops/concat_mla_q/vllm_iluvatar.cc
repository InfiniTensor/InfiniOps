#include "linked/torch/iluvatar/ops/concat_mla_q/vllm_iluvatar.h"

namespace pyinfer::perf {
void concat_mla_q(at::Tensor& ql_nope, at::Tensor& q_pe, at::Tensor& q_out);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarConcatMlaQ::Call(at::Tensor ql_nope, at::Tensor q_pe,
                                  at::Tensor q_out) {
  pyinfer::perf::concat_mla_q(ql_nope, q_pe, q_out);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchConcatMlaQ<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarConcatMlaQ>;

}  // namespace infini::ops::linked::torch
