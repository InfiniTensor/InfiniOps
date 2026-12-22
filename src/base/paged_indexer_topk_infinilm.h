#ifndef INFINI_OPS_BASE_PAGED_INDEXER_TOPK_INFINILM_H_
#define INFINI_OPS_BASE_PAGED_INDEXER_TOPK_INFINILM_H_
#include "common/contract.h"
#include "operator.h"

namespace infini::ops {
// Padded MQA scores [2 * batch, columns]. Each [start, end) slice holds
// at most 2048 valid scores, already in the physical order of the KV pages.
// The output is [batch, 1 or 2, 512], with -1 for unavailable entries.
class PagedIndexerTopkInfinilm : public Operator<PagedIndexerTopkInfinilm> {
 public:
  PagedIndexerTopkInfinilm(const Tensor logits, const Tensor starts,
                           const Tensor ends, Tensor output) {
    if (output.ndim() != 3 || output.size(2) != 512 ||
        (output.size(1) != 1 && output.size(1) != 2) ||
        output.numel() > 2147483647 || output.dtype() != DataType::kInt32 ||
        logits.ndim() != 2 || logits.size(0) != output.size(0) * 2 ||
        logits.dtype() != DataType::kFloat32 || logits.size(1) == 0 ||
        logits.numel() > 2147483647 ||
        starts.shape() != Tensor::Shape{logits.size(0)} ||
        ends.shape() != starts.shape() || starts.dtype() != DataType::kInt32 ||
        ends.dtype() != DataType::kInt32)
      INFINI_OPS_INVALID("Invalid paged indexer selection geometry");
    for (const auto t : {logits, starts, ends, output})
      if (!t.IsContiguous() || t.device() != output.device())
        INFINI_OPS_INVALID("Invalid paged indexer selection storage");
  }
  virtual void operator()(const Tensor logits, const Tensor starts,
                          const Tensor ends, Tensor output) const = 0;
};
}  // namespace infini::ops
#endif
