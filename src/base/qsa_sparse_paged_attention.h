#ifndef INFINI_OPS_BASE_QSA_SPARSE_PAGED_ATTENTION_H_
#define INFINI_OPS_BASE_QSA_SPARSE_PAGED_ATTENTION_H_

#include <climits>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaSparsePagedAttention : public Operator<QsaSparsePagedAttention> {
 public:
  QsaSparsePagedAttention(const Tensor q, const Tensor k_cache,
                          const Tensor v_cache, const Tensor logical_indices,
                          const Tensor block_table, const Tensor token_to_req,
                          const Tensor output_gate, bool use_prefill_config,
                          Tensor out) {
    if (q.ndim() != 3 || k_cache.ndim() != 4 || !k_cache.numel() ||
        k_cache.shape() != v_cache.shape() || q.size(2) != k_cache.size(3) ||
        !q.size(1) || q.size(1) % k_cache.size(2) || out.shape() != q.shape() ||
        output_gate.numel() != q.numel() || logical_indices.ndim() != 2 ||
        logical_indices.size(0) != q.size(0) || logical_indices.size(1) < 2 ||
        block_table.ndim() != 2 || !block_table.numel() ||
        token_to_req.ndim() != 1 || token_to_req.numel() != q.size(0))
      throw std::invalid_argument(
          "qsa_sparse_paged_attention: incompatible shapes");
    for (const auto& t : {q, k_cache, v_cache, output_gate, out})
      if (t.device() != q.device() || t.dtype() != DataType::kBFloat16 ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "qsa_sparse_paged_attention: expected contiguous BF16");
    for (const auto& t : {logical_indices, block_table, token_to_req})
      if (t.device() != q.device() || t.dtype() != DataType::kInt32 ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "qsa_sparse_paged_attention: expected contiguous int32");
  }

  virtual void operator()(const Tensor q, const Tensor k_cache,
                          const Tensor v_cache, const Tensor logical_indices,
                          const Tensor block_table, const Tensor token_to_req,
                          const Tensor output_gate, bool use_prefill_config,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_SPARSE_PAGED_ATTENTION_H_
