#ifndef INFINI_OPS_BASE_QSA_SPARSE_PAGED_ATTENTION_H_
#define INFINI_OPS_BASE_QSA_SPARSE_PAGED_ATTENTION_H_
#include "base/qsa_common.h"
#include "common/contract.h"
#include "operator.h"

namespace infini::ops {

// Consume QsaSelectPagedTokens rows in
// physical page order from KV[2, blocks, page_size, kv_heads, 256]. Each split
// stores a 256-channel numerator, the local maximum and denominator.
class QsaSparsePagedAttention : public Operator<QsaSparsePagedAttention> {
 public:
  // vLLM qwen4_exp/amd/ops/qsa.py. The final writable tensor is the result.
  QsaSparsePagedAttention(Tensor q, Tensor k_cache, Tensor v_cache,
                          Tensor logical_indices, Tensor block_table,
                          Tensor token_to_req, Tensor out) {
    if (q.ndim() != 3 || !q.size(1) || !q.size(2) || k_cache.ndim() != 4 ||
        !k_cache.size(0) || !k_cache.size(1) || k_cache.size(3) != q.size(2) ||
        !k_cache.size(2) || q.size(1) % k_cache.size(2) ||
        k_cache.shape() != v_cache.shape() || out.shape() != q.shape() ||
        logical_indices.ndim() != 2 || logical_indices.size(0) != q.size(0) ||
        !logical_indices.size(1) || block_table.ndim() != 2 ||
        !block_table.size(0) || !block_table.size(1) ||
        token_to_req.ndim() != 1 || token_to_req.size(0) != q.size(0))
      INFINI_OPS_INVALID("Invalid paged QSA dimensions");
    for (const auto& t : {q, k_cache, v_cache, out})
      if (t.device() != q.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kBFloat16)
        INFINI_OPS_INVALID("Expected contiguous BF16 QSA tensors");
    for (const auto& t : {logical_indices, block_table, token_to_req})
      if (t.device() != q.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kInt32)
        INFINI_OPS_INVALID(
            "Expected contiguous int32 QSA indices and metadata");
  }

  virtual void operator()(Tensor q, Tensor k_cache, Tensor v_cache,
                          Tensor logical_indices, Tensor block_table,
                          Tensor token_to_req, Tensor out) const = 0;

  // InfiniLM extension for fused, packed physical groups.
  QsaSparsePagedAttention(Tensor query, Tensor kv, Tensor indices,
                          Tensor partial, Tensor output) {
    if (query.ndim() != 3 || !query.size(0) || !query.size(1) ||
        query.size(2) != qsa::kHeadDim || kv.ndim() != 5 || kv.size(0) != 2 ||
        !kv.size(1) || !kv.size(2) || kv.size(4) != qsa::kHeadDim ||
        !kv.size(3) || query.size(1) % kv.size(3) || indices.ndim() != 2 ||
        indices.size(0) != query.size(0) ||
        indices.size(1) != qsa::kPackedWidth ||
        output.shape() != query.shape() || partial.ndim() != 3 ||
        partial.size(0) != query.size(0) * query.size(1) ||
        partial.size(2) != qsa::kPartialWidth || !partial.size(1))
      INFINI_OPS_INVALID("Invalid QSA attention dimensions");
    if (query.dtype() != DataType::kBFloat16 || !query.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: query");
    if (kv.device() != query.device() || kv.dtype() != DataType::kBFloat16 ||
        !kv.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: kv");
    if (indices.device() != query.device() ||
        indices.dtype() != DataType::kInt32 || !indices.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: indices");
    if (partial.device() != query.device() ||
        partial.dtype() != DataType::kFloat32 || !partial.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: partial");
    if (output.device() != query.device() ||
        output.dtype() != DataType::kBFloat16 || !output.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: output");
  }

  virtual void operator()(Tensor query, Tensor kv, Tensor indices,
                          Tensor partial, Tensor output) const = 0;
};

}  // namespace infini::ops
#endif
