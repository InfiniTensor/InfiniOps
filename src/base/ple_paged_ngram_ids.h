#ifndef INFINI_OPS_BASE_PLE_PAGED_NGRAM_IDS_H_
#define INFINI_OPS_BASE_PLE_PAGED_NGRAM_IDS_H_

#include <cstddef>
#include <limits>

#include "common/contract.h"
#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Qwen4 PLE n-gram id computation over a per-request history pool.
// history is [state_rows, ngram_size - 1]; state_indices[request] selects the
// row a request reads. Row 0 is the canonical fresh row (EOS padded).
// For each token, context[0] = ids[token]; context[shift] is the token
// `shift` positions earlier in the same request, else the request's history
// row (EOS padded on the left). Context entries after an EOS are forced to
// EOS. For ngram = 2..ngram_size:
//   mixed = (u64)context[0] * multipliers[0] ^ ... ^ (u64)context[ngram-1] *
//   multipliers[ngram-1] out[token, (ngram - 2) * heads_per_ngram + head]
//     = floored_mod((i64)mixed, vocab_sizes[idx]) + vocab_offsets[idx]
// Slot indices must be in range. Each destination belongs to one request
// and must not alias another request's source. Keep buffers alive and
// addresses fixed on graph replay. Update indices in stream order.
// Each vocabulary size must be positive. A malformed head yields -1 on device.
class PlePagedNgramIds : public Operator<PlePagedNgramIds> {
 public:
  PlePagedNgramIds(const Tensor ids, const Tensor history,
                   const Tensor state_indices, const Tensor multipliers,
                   const Tensor vocab_sizes, const Tensor vocab_offsets,
                   int64_t sequence, int64_t eos_token_id, int64_t ngram_size,
                   int64_t heads_per_ngram, Tensor out) {
    const int64_t tokens = static_cast<int64_t>(ids.numel());
    if (ngram_size < 2 || ngram_size > 8 || sequence <= 0 ||
        heads_per_ngram <= 0 || heads_per_ngram > INT64_MAX / (ngram_size - 1))
      INFINI_OPS_INVALID("Invalid ngram dimensions");
    const int64_t ngram_heads = (ngram_size - 1) * heads_per_ngram;
    if (!(ids.ndim() == 1 && ids.dtype() == DataType::kInt64))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid ids");
    if (!(history.ndim() == 2 && history.dtype() == DataType::kInt64 &&
          static_cast<int64_t>(history.size(1)) == ngram_size - 1))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid history");
    if (!((state_indices.dtype() == DataType::kInt32 ||
           state_indices.dtype() == DataType::kInt64) &&
          state_indices.ndim() == 1 && tokens % sequence == 0 &&
          static_cast<int64_t>(state_indices.numel()) == tokens / sequence))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid index tensors");
    if (!(multipliers.dtype() == DataType::kInt64 &&
          static_cast<int64_t>(multipliers.numel()) >= ngram_size))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid multipliers");
    if (!(vocab_sizes.dtype() == DataType::kInt64 &&
          vocab_offsets.dtype() == DataType::kInt64 &&
          static_cast<int64_t>(vocab_sizes.numel()) == ngram_heads &&
          static_cast<int64_t>(vocab_offsets.numel()) == ngram_heads))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid vocab_sizes");
    if (!(out.ndim() == 2 && out.dtype() == DataType::kInt64 &&
          static_cast<int64_t>(out.size(0)) == tokens &&
          static_cast<int64_t>(out.size(1)) == ngram_heads))
      INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid out");
    for (const auto& tensor : {ids, history, state_indices, multipliers,
                               vocab_sizes, vocab_offsets, out}) {
      if (!(tensor.device() == ids.device() && tensor.IsContiguous()))
        INFINI_OPS_INVALID("ple_paged_ngram_ids: invalid tensor");
    }
  }

  virtual void operator()(const Tensor ids, const Tensor history,
                          const Tensor state_indices, const Tensor multipliers,
                          const Tensor vocab_sizes, const Tensor vocab_offsets,
                          int64_t sequence, int64_t eos_token_id,
                          int64_t ngram_size, int64_t heads_per_ngram,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
