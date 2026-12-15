#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/fused_deepseek_v2_indexer_postprocess.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarFusedDeepseekV2IndexerPostprocess
    : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor q, at::Tensor kw, at::Tensor norm_weight,
                   at::Tensor norm_bias, at::Tensor positions,
                   at::Tensor cos_sin_cache, int64_t num_cache_tokens,
                   bool is_neox, double eps, double weights_scale,
                   at::Tensor slot_mapping, at::Tensor q_out, at::Tensor k_out,
                   at::Tensor weights_out, at::Tensor kv_cache);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchFusedDeepseekV2IndexerPostprocess<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarFusedDeepseekV2IndexerPostprocess>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<FusedDeepseekV2IndexerPostprocess, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchFusedDeepseekV2IndexerPostprocess<
          linked::torch::iluvatar::
              VllmIluvatarFusedDeepseekV2IndexerPostprocess> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchFusedDeepseekV2IndexerPostprocess<
      linked::torch::iluvatar::VllmIluvatarFusedDeepseekV2IndexerPostprocess>::
      TorchFusedDeepseekV2IndexerPostprocess;
  using linked::torch::TorchFusedDeepseekV2IndexerPostprocess<
      linked::torch::iluvatar::VllmIluvatarFusedDeepseekV2IndexerPostprocess>::
  operator();
};

}  // namespace infini::ops

#endif
