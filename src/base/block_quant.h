#ifndef INFINI_OPS_BASE_BLOCK_QUANT_H_
#define INFINI_OPS_BASE_BLOCK_QUANT_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Last-axis E4M3 groups with power-of-two F32 scales. Outputs are caller-owned,
// byte-backed and disjoint from each other and input; no dequantization occurs.
class BlockQuant : public Operator<BlockQuant> {
 public:
  BlockQuant(const Tensor input, const int64_t group_size, Tensor out,
             Tensor scale) {
    assert(input.ndim() > 0 && group_size > 0);
    assert(input.size(-1) > 0 && input.size(-1) % group_size == 0);
    assert(out.shape() == input.shape());
    Tensor::Shape shape(input.shape().begin(), input.shape().end());
    shape.back() /= group_size;
    assert(scale.shape() == shape);
    assert(input.device() == out.device() && input.device() == scale.device());
  }
  virtual void operator()(const Tensor input, const int64_t group_size,
                          Tensor out, Tensor scale) const = 0;
};
}  // namespace infini::ops
#endif
