#ifndef INFINI_OPS_BASE_SPARSE_INDEXER_TOPK_H_
#define INFINI_OPS_BASE_SPARSE_INDEXER_TOPK_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Select within each device-defined [row_starts, row_ends) column range.
// Indices are relative to the start of the range. Ties prefer lower indices.
// Ranges with at most topk entries are emitted in order and padded with -1.
class SparseIndexerTopk : public Operator<SparseIndexerTopk> {
 public:
  SparseIndexerTopk(const Tensor logits, const Tensor row_starts,
                    const Tensor row_ends, const int64_t topk, Tensor out) {
    assert(logits.ndim() == 2 && out.ndim() == 2);
    assert(logits.size(0) <= out.size(0));
    assert(topk >= 0 && static_cast<size_t>(topk) <= out.size(1));
    assert(logits.device() == out.device());
    for (const auto range : {row_starts, row_ends}) {
      assert(range.ndim() == 1 && range.size(0) >= logits.size(0));
      assert(range.dtype() == DataType::kInt32 ||
             range.dtype() == DataType::kInt64);
      assert(range.device() == logits.device());
    }
  }

  virtual void operator()(const Tensor logits, const Tensor row_starts,
                          const Tensor row_ends, const int64_t topk,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
