#pragma once

#include "aclnnop/aclnn_lightning_indexer_v2_metadata.h"
#include "base/lightning_indexer_metadata.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<LightningIndexerMetadata, Device::Type::kAscend>
    : public LightningIndexerMetadata {
 public:
  using LightningIndexerMetadata::LightningIndexerMetadata;
  bool capture_safe() const override { return false; }

  void operator()(Tensor metadata,
                  const int64_t num_heads_q,
                  const int64_t num_heads_k,
                  const int64_t head_dim,
                  const int64_t topk,
                  const std::optional<Tensor> cu_seqlens_q,
                  const std::optional<Tensor> cu_seqlens_k,
                  const std::optional<Tensor> seqused_q,
                  const std::optional<Tensor> seqused_k,
                  const std::optional<Tensor> cmp_residual_k,
                  const int64_t batch_size,
                  const int64_t max_seqlen_q,
                  const int64_t max_seqlen_k,
                  const std::string layout_q,
                  const std::string layout_k,
                  const int64_t mask_mode,
                  const int64_t cmp_ratio) const override {
    using namespace ascend::elementwise;
    Run(static_cast<aclrtStream>(stream_), "aclnnLightningIndexerV2Metadata",
        aclnnLightningIndexerV2MetadataGetWorkspaceSize, aclnnLightningIndexerV2Metadata,
        View(cu_seqlens_q),
        View(cu_seqlens_k),
        View(seqused_q),
        View(seqused_k),
        View(cmp_residual_k),
        num_heads_q,
        num_heads_k,
        head_dim,
        topk,
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        const_cast<char*>(layout_q.c_str()),
        const_cast<char*>(layout_k.c_str()),
        mask_mode,
        cmp_ratio,
        View(metadata));
  }
};

}  // namespace infini::ops
