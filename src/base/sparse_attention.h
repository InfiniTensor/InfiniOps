#ifndef INFINI_OPS_BASE_SPARSE_ATTENTION_H_
#define INFINI_OPS_BASE_SPARSE_ATTENTION_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Shared K/V sparse attention. Indices and lengths carry all causal masking;
// sink contributes only to the softmax denominator. Output must be disjoint.
class SparseAttention : public Operator<SparseAttention> {
 public:
  SparseAttention(const Tensor q, const Tensor kv, const Tensor indices,
                  const Tensor topk_length, const Tensor sink,
                  const double scale, Tensor out) {
    assert(q.ndim() == 3 && kv.ndim() == 3 && indices.ndim() == 3);
    assert(kv.size(1) == 1 && kv.size(2) == q.size(2));
    assert(indices.size(0) == q.size(0) && indices.size(1) == 1);
    assert(topk_length.shape() == Tensor::Shape{q.size(0)});
    assert(sink.shape() == Tensor::Shape{q.size(1)});
    assert(out.shape() == q.shape());
    assert(kv.dtype() == q.dtype() && out.dtype() == q.dtype());
    for (const auto tensor : {q, kv, indices, topk_length, sink, out})
      assert(tensor.device() == q.device());
  }

  virtual void operator()(const Tensor q, const Tensor kv, const Tensor indices,
                          const Tensor topk_length, const Tensor sink,
                          const double scale, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
