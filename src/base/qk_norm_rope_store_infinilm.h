#ifndef INFINI_OPS_BASE_QK_NORM_ROPE_STORE_INFINILM_H_
#define INFINI_OPS_BASE_QK_NORM_ROPE_STORE_INFINILM_H_
#include "common/contract.h"
#include "operator.h"

namespace infini::ops {
// Paged decode with one 256-token raw ring per sequence. Nonnegative
// slots are unique within a batch. Negative slots represent padded rows.
class QkNormRopeStoreInfinilm : public Operator<QkNormRopeStoreInfinilm> {
 public:
  QkNormRopeStoreInfinilm(const Tensor query, const Tensor key,
                          const Tensor weight, const Tensor positions,
                          const Tensor cache, const Tensor starts,
                          const Tensor slots, float eps, Tensor query_out,
                          Tensor raw) {
    if (query.ndim() != 3 || query.size(2) != 512 || query.size(1) == 0 ||
        query.dtype() != DataType::kBFloat16 ||
        query_out.shape() != query.shape() ||
        query_out.dtype() != query.dtype() ||
        key.shape() != Tensor::Shape{query.size(0), 512} ||
        key.dtype() != query.dtype() || key.stride(1) != 1 ||
        key.stride(0) < 512 || weight.shape() != Tensor::Shape{512} ||
        weight.dtype() != query.dtype() || positions.numel() != query.size(0) ||
        positions.dtype() != DataType::kInt64 || cache.ndim() != 2 ||
        cache.size(1) != 64 || cache.dtype() != DataType::kFloat32)
      INFINI_OPS_INVALID("Invalid DeepSeek QK normalization layout");
    if (starts.ndim() != 1 || starts.size(0) == 0 ||
        slots.shape() != starts.shape() || starts.dtype() != DataType::kInt32 ||
        slots.dtype() != DataType::kInt32 || query.size(0) % starts.size(0) ||
        query.size(0) / starts.size(0) > 256 || raw.ndim() != 2 ||
        raw.dtype() != DataType::kUInt8 || raw.size(1) < 256 * 584 ||
        raw.stride(0) % 8)
      INFINI_OPS_INVALID("Invalid DeepSeek raw page layout");
    for (const auto t :
         {query, weight, positions, cache, starts, slots, query_out, raw})
      if (t.device() != key.device() || !t.IsContiguous())
        INFINI_OPS_INVALID("Invalid DeepSeek decode storage");
  }
  virtual void operator()(const Tensor query, const Tensor key,
                          const Tensor weight, const Tensor positions,
                          const Tensor cache, const Tensor starts,
                          const Tensor slots, float eps, Tensor query_out,
                          Tensor raw) const = 0;
};
}  // namespace infini::ops
#endif
