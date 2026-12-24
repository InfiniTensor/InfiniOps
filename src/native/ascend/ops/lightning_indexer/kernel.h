#pragma once

#include "aclnnop/aclnn_lightning_indexer_v2.h"
#include "base/lightning_indexer.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<LightningIndexer, Device::Type::kAscend>
    : public LightningIndexer {
 public:
  using LightningIndexer::LightningIndexer;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor q,
                  const Tensor k,
                  const Tensor w,
                  const int64_t topk,
                  const std::optional<Tensor> cu_seqlens_q,
                  const std::optional<Tensor> cu_seqlens_k,
                  const std::optional<Tensor> seqused_q,
                  const std::optional<Tensor> seqused_k,
                  const std::optional<Tensor> cmp_residual_k,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> output_idx_offset,
                  const std::optional<Tensor> metadata,
                  const int64_t max_seqlen_q,
                  const std::string layout_q,
                  const std::string layout_k,
                  const int64_t mask_mode,
                  const int64_t cmp_ratio,
                  const int64_t return_value,
                  Tensor sparse_indices,
                  Tensor sparse_values) const override {
    using namespace ascend::elementwise;
    Run(static_cast<aclrtStream>(stream_), "aclnnLightningIndexerV2",
        aclnnLightningIndexerV2GetWorkspaceSize, aclnnLightningIndexerV2,
        View(q),
        View(k),
        View(w),
        View(cu_seqlens_q),
        View(cu_seqlens_k),
        View(seqused_q),
        View(seqused_k),
        View(cmp_residual_k),
        View(block_table),
        View(output_idx_offset),
        View(metadata),
        topk,
        max_seqlen_q,
        const_cast<char*>(layout_q.c_str()),
        const_cast<char*>(layout_k.c_str()),
        mask_mode,
        cmp_ratio,
        return_value,
        View(sparse_indices),
        View(sparse_values));
  }
};

}  // namespace infini::ops
