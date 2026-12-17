#pragma once

#include "operator.h"

namespace infini::ops {

// Select logical compressed rows for the C4 attention indexer. BF16 query,
// cache and weights follow vLLM's paged indexer. Positions mask the visible
// compressed rows per query, including inside chunked prefill.
class MaskedIndexerSelectPagedKv : public Operator<MaskedIndexerSelectPagedKv> {
 public:
  MaskedIndexerSelectPagedKv(Tensor query, Tensor k_cache, Tensor weights,
                             Tensor kv_cache_block_table,
                             std::optional<Tensor> cu_seq_q_lens,
                             Tensor positions, int64_t index_topk,
                             double softmax_scale, Tensor sparse_block_table,
                             Tensor sparse_context_lens,
                             int64_t compress_ratio) {}

  virtual void operator()(Tensor query, Tensor k_cache, Tensor weights,
                          Tensor kv_cache_block_table,
                          std::optional<Tensor> cu_seq_q_lens, Tensor positions,
                          int64_t index_topk, double softmax_scale,
                          Tensor sparse_block_table, Tensor sparse_context_lens,
                          int64_t compress_ratio) const = 0;
};

}  // namespace infini::ops
