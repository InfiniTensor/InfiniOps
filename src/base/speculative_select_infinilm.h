#ifndef INFINI_OPS_BASE_SPECULATIVE_SELECT_INFINILM_H_
#define INFINI_OPS_BASE_SPECULATIVE_SELECT_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Custom InfiniLM operator to select the next MTP seed, hidden state, and
// target token from the result of `SpeculativeAcceptInfinilm`.
class SpeculativeSelectInfinilm : public Operator<SpeculativeSelectInfinilm> {
 public:
  SpeculativeSelectInfinilm(const Tensor accepted, const Tensor sampled,
                            const Tensor hidden, Tensor next, Tensor seed,
                            Tensor out) {
    assert(sampled.ndim() == 2 && hidden.ndim() == 4);
    assert(accepted.size(0) == sampled.size(0) &&
           accepted.size(1) == sampled.size(1) + 3);
    assert(hidden.size(0) == sampled.size(0) &&
           hidden.size(1) == sampled.size(1));
    assert((next.shape() == Tensor::Shape{sampled.size(0), 1}) &&
           seed.shape() == next.shape());
    assert((out.shape() ==
            Tensor::Shape{hidden.size(0), 1, hidden.size(2), hidden.size(3)}));
    for (const auto t : {accepted, sampled, next, seed})
      assert(t.dtype() == DataType::kInt64);
    assert(hidden.dtype() == DataType::kBFloat16 &&
           out.dtype() == hidden.dtype());
    for (const auto t : {accepted, sampled, hidden, next, seed, out}) {
      assert(t.IsContiguous() && t.device() == hidden.device());
    }
  }
  virtual void operator()(const Tensor accepted, const Tensor sampled,
                          const Tensor hidden, Tensor next, Tensor seed,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
