#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator.h"

namespace infini::ops {

// cann_ops_transformer 9.3.0.P253, generic_block_sparse_attention_metadata (default overload)
// Defaults are resolved by the caller. Tuple outputs use caller-owned storage.
class GenericBlockSparseAttentionMetadata : public Operator<GenericBlockSparseAttentionMetadata> {
 public:
  GenericBlockSparseAttentionMetadata(const Tensor sparse_block_idx,
                                      const Tensor sparse_block_count,
                                      const int64_t num_heads_q,
                                      const int64_t num_heads_kv,
                                      const int64_t head_dim,
                                      const std::vector<int64_t> block_shape,
                                      const std::optional<Tensor> cu_seqlens_q,
                                      const std::optional<Tensor> cu_seqlens_kv,
                                      const std::optional<Tensor> seqused_q,
                                      const std::optional<Tensor> seqused_kv,
                                      const int64_t max_seqlen_q,
                                      const int64_t max_seqlen_kv,
                                      const std::string layout_q,
                                      const std::string layout_kv,
                                      const int64_t layout_sparse_pattern,
                                      const int64_t mask_mode,
                                      const int64_t quant_mode,
                                      const int64_t softmax_precision,
                                      const int64_t win_left,
                                      const int64_t win_right,
                                      const int64_t residual_block_mode,
                                      const bool is_consistent_topk,
                                      Tensor metadata) {
    if (block_shape.size() != 2 || block_shape[0] <= 0 || block_shape[1] <= 0)
      throw std::invalid_argument("expected two positive block dimensions");
    if (!metadata.IsContiguous() || metadata.dtype() != DataType::kInt32 ||
        metadata.ndim() != 1 || !metadata.numel())
      throw std::invalid_argument("metadata must be a contiguous int32 vector");
  }

  virtual void operator()(const Tensor sparse_block_idx,
                          const Tensor sparse_block_count,
                          const int64_t num_heads_q,
                          const int64_t num_heads_kv,
                          const int64_t head_dim,
                          const std::vector<int64_t> block_shape,
                          const std::optional<Tensor> cu_seqlens_q,
                          const std::optional<Tensor> cu_seqlens_kv,
                          const std::optional<Tensor> seqused_q,
                          const std::optional<Tensor> seqused_kv,
                          const int64_t max_seqlen_q,
                          const int64_t max_seqlen_kv,
                          const std::string layout_q,
                          const std::string layout_kv,
                          const int64_t layout_sparse_pattern,
                          const int64_t mask_mode,
                          const int64_t quant_mode,
                          const int64_t softmax_precision,
                          const int64_t win_left,
                          const int64_t win_right,
                          const int64_t residual_block_mode,
                          const bool is_consistent_topk,
                          Tensor metadata) const = 0;
};

}  // namespace infini::ops
