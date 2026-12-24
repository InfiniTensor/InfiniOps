#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator.h"

namespace infini::ops {

// cann_ops_transformer 9.3.0.P253, lightning_indexer (default overload)
// Defaults are resolved by the caller. Tuple outputs use caller-owned storage.
class LightningIndexer : public Operator<LightningIndexer> {
 public:
  LightningIndexer(const Tensor q,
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
                   Tensor sparse_values) {
    if (topk <= 0 || cmp_ratio <= 0)
      throw std::invalid_argument("topk and cmp_ratio must be positive");
    if (sparse_indices.dtype() != DataType::kInt32 ||
        sparse_values.dtype() != DataType::kFloat32 ||
        (return_value ? sparse_values.shape() != sparse_indices.shape()
                      : sparse_values.numel() != 0))
      throw std::invalid_argument("invalid lightning indexer outputs");
  }

  virtual void operator()(const Tensor q,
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
                          Tensor sparse_values) const = 0;
};

}  // namespace infini::ops
