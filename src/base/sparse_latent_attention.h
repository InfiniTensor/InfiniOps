#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Custom inference-only variant of FlashMLA sparse prefill. One latent is
// both K and V. The top-k list already includes any local window. A negative
// index is padding. The per-head sink contributes mass but no value.
class SparseLatentAttention : public Operator<SparseLatentAttention> {
 public:
  SparseLatentAttention(const Tensor q, const Tensor kv, const Tensor indices,
                        const Tensor sink, float scale, Tensor out) {
    if (q.ndim() != 3 || kv.ndim() != 3 || !q.size(1) || !q.size(2) ||
        kv.size(1) != 1 || kv.size(2) != q.size(2) ||
        out.shape() != q.shape() || q.dtype() != DataType::kBFloat16 ||
        kv.dtype() != q.dtype() || out.dtype() != q.dtype() ||
        indices.ndim() != 3 || indices.size(0) != q.size(0) ||
        indices.size(1) != 1 || indices.dtype() != DataType::kInt32 ||
        sink.ndim() != 1 || sink.size(0) != q.size(1) ||
        sink.dtype() != DataType::kFloat32 || !std::isfinite(scale))
      throw std::invalid_argument(
          "SparseLatentAttention expects BF16 Q [T,H,D], KV [N,1,D], I32 "
          "indices [T,1,K], F32 sink [H] and BF16 out [T,H,D]");
    for (const auto& t : {q, kv, indices, sink, out}) {
      if (!t.IsContiguous() || t.device() != q.device())
        throw std::invalid_argument(
            "SparseLatentAttention requires contiguous tensors on one device");
    }
  }
  virtual void operator()(const Tensor q, const Tensor kv, const Tensor indices,
                          const Tensor sink, float scale, Tensor out) const = 0;
};
}  // namespace infini::ops
