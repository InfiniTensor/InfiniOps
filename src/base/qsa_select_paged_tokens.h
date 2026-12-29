#ifndef INFINI_OPS_BASE_QSA_SELECT_PAGED_TOKENS_H_
#define INFINI_OPS_BASE_QSA_SELECT_PAGED_TOKENS_H_
#include "base/qsa_common.h"
#include "common/contract.h"
#include "operator.h"

namespace infini::ops {

// Qwen4 BF16 index projection [T, (4+1)*128] with checkpoint RMS deltas.
// Each physical page carries [page_size, 136] channels, including M-RoPE
// coordinates. The explicit prepare_only flag skips selection. Otherwise the
// score width must cover the maximum visible group count in the scheduled
// batch. Each indices row contains up to 512 physical group starts, the exact
// number of selected tokens, and the physical start of any trailing group.
class QsaSelectPagedTokens : public Operator<QsaSelectPagedTokens> {
 public:
  // vLLM qwen4_exp/amd/ops/qsa.py. The final writable tensor is the result.
  QsaSelectPagedTokens(Tensor q, Tensor k_cache, Tensor page_table,
                       Tensor token_to_req, Tensor query_positions,
                       Tensor sequence_lengths, int64_t token_topk,
                       int64_t compress_ratio, bool single_row_decode,
                       std::optional<int64_t> max_seq_len, bool has_prefill,
                       Tensor out) {
    if (q.ndim() != 3 || !q.size(1) || !q.size(2) || k_cache.ndim() != 4 ||
        !k_cache.size(0) || !k_cache.size(1) || k_cache.size(2) != 1 ||
        k_cache.size(3) != q.size(2) || q.dtype() != DataType::kBFloat16 ||
        k_cache.dtype() != q.dtype() || q.device() != k_cache.device() ||
        !q.IsContiguous() || !k_cache.IsContiguous())
      INFINI_OPS_INVALID("Expected BF16 Q[T,H,D] and compressed K[P,S,1,D]");
    if (page_table.ndim() != 2 || !page_table.size(0) || !page_table.size(1) ||
        token_to_req.ndim() != 1 || token_to_req.numel() != q.size(0) ||
        query_positions.shape() != token_to_req.shape() ||
        sequence_lengths.ndim() != 1 ||
        sequence_lengths.size(0) != page_table.size(0) || out.ndim() != 2 ||
        out.size(0) != q.size(0) || token_topk <= 0 || compress_ratio <= 0 ||
        token_topk % compress_ratio ||
        out.size(1) != size_t(token_topk) + size_t(compress_ratio) - 1 ||
        (max_seq_len && *max_seq_len <= 0))
      INFINI_OPS_INVALID("Invalid QSA selection metadata or budget");
    for (const auto& t :
         {page_table, token_to_req, query_positions, sequence_lengths, out})
      if (t.device() != q.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kInt32)
        INFINI_OPS_INVALID(
            "QSA selection expects contiguous int32 metadata and output");
  }

  virtual void operator()(Tensor q, Tensor k_cache, Tensor page_table,
                          Tensor token_to_req, Tensor query_positions,
                          Tensor sequence_lengths, int64_t token_topk,
                          int64_t compress_ratio, bool single_row_decode,
                          std::optional<int64_t> max_seq_len, bool has_prefill,
                          Tensor out) const = 0;

  // InfiniLM extension for fused, packed physical groups.
  QsaSelectPagedTokens(Tensor projection, Tensor q_weight, Tensor k_weight,
                       Tensor positions, Tensor lengths, Tensor offsets,
                       Tensor table, Tensor slots, float eps, float theta,
                       bool prepare_only, Tensor cache, Tensor scores,
                       Tensor indices) {
    if (projection.ndim() != 2 || projection.size(1) != qsa::kProjection ||
        !projection.size(0))
      INFINI_OPS_INVALID("QSA projection must have shape [tokens, 640]");
    auto n = projection.size(0);
    // The kernel uses axis-major M-RoPE positions with a pitch of T.
    if (!((positions.ndim() == 1 && positions.size(0) == n) ||
          (positions.ndim() == 2 && positions.size(0) == 3 &&
           positions.size(1) == n)))
      INFINI_OPS_INVALID("QSA positions must have shape [T] or [3, T]");
    if (projection.numel() != n * qsa::kProjection ||
        q_weight.numel() != qsa::kIndexDim ||
        k_weight.numel() != qsa::kIndexDim || lengths.ndim() != 1 ||
        !lengths.numel() || lengths.numel() > n || table.ndim() != 2 ||
        !table.size(1) || table.size(0) != lengths.numel() ||
        slots.numel() != n ||
        (n != lengths.numel() && offsets.numel() != lengths.numel() + 1) ||
        cache.ndim() != 3 || !cache.size(0) || !cache.size(1) ||
        cache.size(2) != qsa::kCacheStride || cache.size(1) % qsa::kGroup ||
        scores.ndim() != 2 || scores.size(0) != n || !scores.size(1) ||
        (!prepare_only && scores.size(1) < (qsa::kGroups + 1)) ||
        indices.ndim() != 2 || indices.size(0) != n ||
        indices.size(1) != qsa::kPackedWidth || !(eps > 0) || !(theta > 0))
      INFINI_OPS_INVALID("Invalid QSA indexer dimensions");
    if (projection.dtype() != DataType::kBFloat16 || !projection.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: projection");
    if (q_weight.device() != projection.device() ||
        q_weight.dtype() != DataType::kBFloat16 || !q_weight.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: q_weight");
    if (k_weight.device() != projection.device() ||
        k_weight.dtype() != DataType::kBFloat16 || !k_weight.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: k_weight");
    if (positions.device() != projection.device() ||
        positions.dtype() != DataType::kInt64 || !positions.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: positions");
    if (lengths.device() != projection.device() ||
        lengths.dtype() != DataType::kInt32 || !lengths.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: lengths");
    if (offsets.device() != projection.device() ||
        offsets.dtype() != DataType::kInt32 || !offsets.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: offsets");
    if (table.device() != projection.device() ||
        table.dtype() != DataType::kInt32 || table.stride(1) != 1)
      INFINI_OPS_INVALID("Invalid QSA tensor: table");
    if (slots.device() != projection.device() ||
        slots.dtype() != DataType::kInt64 || !slots.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: slots");
    if (cache.device() != projection.device() ||
        cache.dtype() != DataType::kBFloat16 || !cache.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: cache");
    if (scores.device() != projection.device() ||
        scores.dtype() != DataType::kFloat32 || !scores.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: scores");
    if (indices.device() != projection.device() ||
        indices.dtype() != DataType::kInt32 || !indices.IsContiguous())
      INFINI_OPS_INVALID("Invalid QSA tensor: indices");
  }

  virtual void operator()(Tensor projection, Tensor q_weight, Tensor k_weight,
                          Tensor positions, Tensor lengths, Tensor offsets,
                          Tensor table, Tensor slots, float eps, float theta,
                          bool prepare_only, Tensor cache, Tensor scores,
                          Tensor indices) const = 0;
};

}  // namespace infini::ops
#endif
