#ifndef INFINI_OPS_BASE_QSA_SELECT_PAGED_DECODE_H_
#define INFINI_OPS_BASE_QSA_SELECT_PAGED_DECODE_H_

#include <climits>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaSelectPagedDecode : public Operator<QsaSelectPagedDecode> {
 public:
  QsaSelectPagedDecode(const Tensor q, const Tensor k_cache,
                       const Tensor page_table, const Tensor visible_blocks,
                       int64_t token_topk, int64_t compress_ratio,
                       int64_t decode_query_len, Tensor block_indices) {
    if (q.ndim() != 3 || k_cache.ndim() != 4 || !k_cache.numel() ||
        k_cache.size(2) != 1 || k_cache.size(3) != q.size(2) ||
        page_table.ndim() != 2 || !page_table.numel() ||
        visible_blocks.ndim() != 1 || visible_blocks.numel() != q.size(0) ||
        compress_ratio <= 0 || token_topk <= 0 || token_topk % compress_ratio ||
        block_indices.ndim() != 2 || block_indices.size(0) != q.size(0) ||
        block_indices.size(1) != token_topk / compress_ratio ||
        decode_query_len <= 0 || q.size(0) % decode_query_len ||
        q.size(0) / decode_query_len != page_table.size(0))
      throw std::invalid_argument(
          "qsa_select_paged_decode: incompatible dimensions");
    for (const auto& t : {page_table, visible_blocks, block_indices})
      if (t.device() != q.device() || t.dtype() != DataType::kInt32 ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "qsa_select_paged_decode: expected contiguous int32 metadata");
    if (q.device() != k_cache.device() || q.dtype() != k_cache.dtype() ||
        !q.IsContiguous() || !k_cache.IsContiguous())
      throw std::invalid_argument(
          "qsa_select_paged_decode: incompatible Q and cache");
  }

  virtual void operator()(const Tensor q, const Tensor k_cache,
                          const Tensor page_table, const Tensor visible_blocks,
                          int64_t token_topk, int64_t compress_ratio,
                          int64_t decode_query_len,
                          Tensor block_indices) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_SELECT_PAGED_DECODE_H_
