#pragma once

#include "operator.h"

namespace infini::ops {

// Block coreset of the Clover router. For every block of `block_size` rows it
// aggregates the softmax probabilities of the top-`top_k` experts of each row
// and keeps, most massive first, the experts that carry `top_p` of that mass;
// the logits of the other experts become -inf. `logits` and `out` are
// contiguous `[tokens, 256]`. A provider allocates its workspace when the
// caller provides none.
//
// `top_k` is the routing width of the model. Only 8 is implemented, which is
// the width the kernels are written for.
class CloverCoreset : public Operator<CloverCoreset> {
 public:
  CloverCoreset(const Tensor logits, size_t block_size, size_t top_k,
                double top_p, Tensor out) {
    assert(top_k == 8 && "CloverCoreset: only a top-k of 8 is implemented.");
    assert(logits.ndim() == 2 && logits.size(1) == 256 && block_size > 0 &&
           block_size <= 32 && logits.size(0) % block_size == 0 &&
           out.shape() == logits.shape() && out.dtype() == logits.dtype() &&
           logits.IsContiguous() && out.IsContiguous() &&
           logits.device() == out.device() && top_p > 0 && top_p <= 1 &&
           "CloverCoreset: invalid logits, block size or routing mass.");
  }

  virtual void operator()(const Tensor logits, size_t block_size,
                          size_t top_k, double top_p, Tensor out) const = 0;
};

}  // namespace infini::ops
