#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator.h"

namespace infini::ops {

// cann_ops_transformer 9.3.0.P253, lightning_indexer_metadata (default overload)
// Defaults are resolved by the caller. Tuple outputs use caller-owned storage.
class LightningIndexerMetadata : public Operator<LightningIndexerMetadata> {
 public:
  LightningIndexerMetadata(Tensor metadata,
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
                           const int64_t cmp_ratio) {
    if (!metadata.IsContiguous() || metadata.dtype() != DataType::kInt32 ||
        metadata.ndim() != 1 || !metadata.numel())
      throw std::invalid_argument("metadata must be a contiguous int32 vector");
    if (topk <= 0 || cmp_ratio <= 0)
      throw std::invalid_argument("topk and cmp_ratio must be positive");
  }

  virtual void operator()(Tensor metadata,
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
                          const int64_t cmp_ratio) const = 0;
};

}  // namespace infini::ops
