#pragma once

#include <stdexcept>
#include <optional>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/gbsa_input_preparation.py
class PrepareQsaGbsaInputs : public Operator<PrepareQsaGbsaInputs> {
 public:
  PrepareQsaGbsaInputs(const Tensor compact_indices, const Tensor logical_positions,
                 const Tensor seq_lens, const Tensor token_to_req, const Tensor block_table,
                 const int64_t num_kv_heads, const std::optional<Tensor> query_start_loc,
                 const bool sort_complete_groups, Tensor sparse_idx, Tensor sparse_count,
                 Tensor visible, Tensor cu_query, Tensor row_table) {
    for (const auto& t : {compact_indices, logical_positions, seq_lens, token_to_req,
                          block_table, sparse_idx, sparse_count, visible, cu_query, row_table}) {
      if (t.device() != compact_indices.device() || !t.IsContiguous() ||
          (t.dtype() != DataType::kInt32 && t.dtype() != DataType::kInt64))
        throw std::invalid_argument("invalid GBSA metadata");
    }
    if (compact_indices.ndim() != 2 || compact_indices.size(1) <= 3 ||
        compact_indices.size(1) > 515 || num_kv_heads < 1 || block_table.ndim() != 2 ||
        seq_lens.ndim() != 1 || block_table.size(0) != seq_lens.numel() ||
        compact_indices.dtype() != DataType::kInt32 || sparse_idx.dtype() != DataType::kInt32 ||
        sparse_count.dtype() != DataType::kInt32 || row_table.dtype() != block_table.dtype())
      throw std::invalid_argument("invalid GBSA shape or dtype");
    const auto n = compact_indices.size(0);
    const auto h = static_cast<size_t>(num_kv_heads);
    if (sparse_idx.shape() != Tensor::Shape{h, n, compact_indices.size(1) - 3} ||
        sparse_count.shape() != Tensor::Shape{h, n} ||
        token_to_req.numel() != n || logical_positions.numel() != n)
      throw std::invalid_argument("invalid GBSA selection");
    if (query_start_loc) {
      if (query_start_loc->numel() != seq_lens.numel() + 1 ||
          query_start_loc->device() != seq_lens.device() ||
          query_start_loc->dtype() != cu_query.dtype() || !query_start_loc->IsContiguous() ||
          visible.shape() != seq_lens.shape() || visible.dtype() != seq_lens.dtype() ||
          cu_query.shape() != query_start_loc->shape() || row_table.shape() != block_table.shape())
        throw std::invalid_argument("invalid GBSA request layout");
    } else if (visible.numel() != n || cu_query.numel() != n + 1 ||
               row_table.shape() != Tensor::Shape{n, block_table.size(1)} ||
               visible.dtype() != DataType::kInt32 || cu_query.dtype() != DataType::kInt64) {
      throw std::invalid_argument("invalid GBSA row layout");
    }
  }

  virtual void operator()(const Tensor compact_indices, const Tensor logical_positions,
                 const Tensor seq_lens, const Tensor token_to_req, const Tensor block_table,
                 const int64_t num_kv_heads, const std::optional<Tensor> query_start_loc,
                 const bool sort_complete_groups, Tensor sparse_idx, Tensor sparse_count,
                 Tensor visible, Tensor cu_query, Tensor row_table) const = 0;
};

}  // namespace infini::ops
