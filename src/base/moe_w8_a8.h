#pragma once

#include "operator.h"

namespace infini::ops {

// NN experts. w13[E,H,2P] and w2[E,P,H] have one FP32 scale per
// output channel. Route weights and indices are [tokens, top_k].
class MoeW8A8 : public Operator<MoeW8A8> {
 public:
  static constexpr bool kAutomaticDefault = true;
  MoeW8A8(Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
          const Tensor s13, const Tensor s2, const Tensor weights,
          const Tensor ids) {}
  virtual void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                          const Tensor w2, const Tensor s13, const Tensor s2,
                          const Tensor weights, const Tensor ids) const = 0;
};

}  // namespace infini::ops
