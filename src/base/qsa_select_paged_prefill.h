#ifndef INFINI_OPS_BASE_QSA_SELECT_PAGED_PREFILL_H_
#define INFINI_OPS_BASE_QSA_SELECT_PAGED_PREFILL_H_

#include <climits>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaSelectPagedPrefill : public Operator<QsaSelectPagedPrefill> {
 public:
  QsaSelectPagedPrefill(const Tensor q, const Tensor k_cache,
                        const Tensor page_table, const Tensor query_start_loc,
                        const Tensor visible_blocks, int64_t token_topk,
                        int64_t compress_ratio, int64_t max_query_len,
                        Tensor block_indices, int64_t max_seq_len) {
    if (q.ndim() != 3 || k_cache.ndim() != 4 || !k_cache.numel() ||
        k_cache.size(2) != 1 || k_cache.size(3) != q.size(2) ||
        page_table.ndim() != 2 || !page_table.numel() ||
        visible_blocks.ndim() != 1 || visible_blocks.numel() != q.size(0) ||
        compress_ratio <= 0 || token_topk <= 0 || token_topk % compress_ratio ||
        block_indices.ndim() != 2 || block_indices.size(0) != q.size(0) ||
        block_indices.size(1) != token_topk / compress_ratio ||
        max_query_len <= 0 || max_seq_len <= 0 || query_start_loc.ndim() != 1 ||
        query_start_loc.numel() != page_table.size(0) + 1)
      throw std::invalid_argument(
          "qsa_select_paged_prefill: incompatible dimensions");
    for (const auto& t :
         {page_table, query_start_loc, visible_blocks, block_indices})
      if (t.device() != q.device() || t.dtype() != DataType::kInt32 ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "qsa_select_paged_prefill: expected contiguous int32 metadata");
    if (q.device() != k_cache.device() || q.dtype() != k_cache.dtype() ||
        !q.IsContiguous() || !k_cache.IsContiguous())
      throw std::invalid_argument(
          "qsa_select_paged_prefill: incompatible Q and cache");
  }

  virtual void operator()(const Tensor q, const Tensor k_cache,
                          const Tensor page_table, const Tensor query_start_loc,
                          const Tensor visible_blocks, int64_t token_topk,
                          int64_t compress_ratio, int64_t max_query_len,
                          Tensor block_indices, int64_t max_seq_len) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_SELECT_PAGED_PREFILL_H_
