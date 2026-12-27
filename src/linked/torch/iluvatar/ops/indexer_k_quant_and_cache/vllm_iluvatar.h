#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_INDEXER_K_QUANT_AND_CACHE_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_INDEXER_K_QUANT_AND_CACHE_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/indexer_k_quant_and_cache.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarIndexerKQuantAndCache : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor k, at::Tensor kv_cache, at::Tensor slot_mapping,
                   int64_t quant_block_size, std::string scale_fmt);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchIndexerKQuantAndCache<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarIndexerKQuantAndCache>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<IndexerKQuantAndCache, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchIndexerKQuantAndCache<
          linked::torch::iluvatar::VllmIluvatarIndexerKQuantAndCache> {
 public:
  using linked::torch::TorchIndexerKQuantAndCache<
      linked::torch::iluvatar::VllmIluvatarIndexerKQuantAndCache>::
      TorchIndexerKQuantAndCache;
  using linked::torch::TorchIndexerKQuantAndCache<
      linked::torch::iluvatar::VllmIluvatarIndexerKQuantAndCache>::operator();
};

}  // namespace infini::ops

#endif
