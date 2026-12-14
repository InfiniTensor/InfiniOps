#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/compute_block_sparse_mqa_logits.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarComputeBlockSparseMqaLogits : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor q, at::Tensor kv_cache, at::Tensor cu_seqlens_q,
                   at::Tensor cu_seqlens_kv, at::Tensor block_table,
                   at::Tensor weights, int64_t max_q_len, int64_t max_kv_len,
                   int64_t max_context_len, at::Tensor logits);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchComputeBlockSparseMqaLogits<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarComputeBlockSparseMqaLogits>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<ComputeBlockSparseMqaLogits, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchComputeBlockSparseMqaLogits<
          linked::torch::iluvatar::VllmIluvatarComputeBlockSparseMqaLogits> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchComputeBlockSparseMqaLogits<
      linked::torch::iluvatar::VllmIluvatarComputeBlockSparseMqaLogits>::
      TorchComputeBlockSparseMqaLogits;
  using linked::torch::TorchComputeBlockSparseMqaLogits<
      linked::torch::iluvatar::VllmIluvatarComputeBlockSparseMqaLogits>::
  operator();
};

}  // namespace infini::ops

#endif
