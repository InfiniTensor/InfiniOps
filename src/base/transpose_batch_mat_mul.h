#ifndef INFINI_OPS_BASE_TRANSPOSE_BATCH_MAT_MUL_H_
#define INFINI_OPS_BASE_TRANSPOSE_BATCH_MAT_MUL_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Token-major grouped matmul: [tokens, groups, K] times [groups, K, N]
// produces [tokens, groups, N] without materializing either transpose.
class TransposeBatchMatMul : public Operator<TransposeBatchMatMul> {
 public:
  static constexpr bool kAutomaticDefault = true;

  TransposeBatchMatMul(const Tensor input, const Tensor weight, Tensor output) {
  }

  // A checkpoint RHS may be stored as [groups, N, K].
  TransposeBatchMatMul(const Tensor input, const Tensor weight,
                       bool transpose_rhs, Tensor output) {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          Tensor output) const = 0;

  virtual void operator()(const Tensor input, const Tensor weight,
                          bool transpose_rhs, Tensor output) const = 0;
};

}  // namespace infini::ops

#endif
