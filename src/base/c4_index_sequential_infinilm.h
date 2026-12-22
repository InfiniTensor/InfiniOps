#pragma once

#include "operator.h"

namespace infini::ops {

// Updates the C4 index-key cache and lists up to 512 visible keys in logical
// order.
class C4IndexSequentialInfinilm : public Operator<C4IndexSequentialInfinilm> {
 public:
  static constexpr size_t kMaxCandidates = 512;

  C4IndexSequentialInfinilm(const Tensor key, const Tensor slots,
                            const Tensor pages, const Tensor lengths,
                            Tensor cache, Tensor out) {
    (void)key;
    (void)slots;
    (void)pages;
    (void)lengths;
    (void)cache;
    (void)out;
  }

  virtual void operator()(const Tensor key, const Tensor slots,
                          const Tensor pages, const Tensor lengths,
                          Tensor cache, Tensor out) const = 0;
};

}  // namespace infini::ops
