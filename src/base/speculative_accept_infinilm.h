#ifndef INFINI_OPS_BASE_SPECULATIVE_ACCEPT_INFINILM_H_
#define INFINI_OPS_BASE_SPECULATIVE_ACCEPT_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Custom InfiniLM operator for greedy single-chain verification and commit.
// `limits[B,2+E]` contains the positive remaining output length, the
// already-emitted anchor flag, and EOS IDs (-1 for unused entries).
// `out[B,L+3]` contains committed and matched prefix lengths followed by
// tokens and the correction or bonus token. Unused token columns are zero.
class SpeculativeAcceptInfinilm : public Operator<SpeculativeAcceptInfinilm> {
 public:
  SpeculativeAcceptInfinilm(const Tensor draft, const Tensor verified,
                            const Tensor limits, Tensor out) {
    assert(draft.ndim() == 2 && draft.shape() == verified.shape());
    assert(limits.ndim() == 2 && limits.size(0) == draft.size(0) &&
           limits.size(1) >= 2);
    assert((out.shape() == Tensor::Shape{draft.size(0), draft.size(1) + 3}));
    for (const auto t : {draft, verified, limits, out}) {
      assert(t.dtype() == DataType::kInt64 && t.IsContiguous());
      assert(t.device() == draft.device());
    }
  }
  virtual void operator()(const Tensor draft, const Tensor verified,
                          const Tensor limits, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
