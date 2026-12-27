#include "linked/torch/iluvatar/ops/select_decode_topk_block_indices/vllm_iluvatar.h"

namespace pyinfer::perf {
void select_decode_topk_block_indices(const at::Tensor& logits,
                                      const at::Tensor& seq_lens,
                                      at::Tensor& topk_indices);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarSelectDecodeTopkBlockIndices::Call(at::Tensor logits,
                                                    at::Tensor seq_lens,
                                                    at::Tensor topk_indices) {
  pyinfer::perf::select_decode_topk_block_indices(logits, seq_lens,
                                                  topk_indices);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchSelectDecodeTopkBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarSelectDecodeTopkBlockIndices>;

}  // namespace infini::ops::linked::torch
