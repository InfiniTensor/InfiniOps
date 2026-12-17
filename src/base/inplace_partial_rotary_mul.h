#ifndef INFINI_OPS_BASE_INPLACE_PARTIAL_ROTARY_MUL_H_
#define INFINI_OPS_BASE_INPLACE_PARTIAL_ROTARY_MUL_H_

#include <cstdint>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class InplacePartialRotaryMul : public Operator<InplacePartialRotaryMul> {
 public:
  static constexpr bool kAutomaticDefault = true;

  InplacePartialRotaryMul(Tensor x, const Tensor cos, const Tensor sin,
                          int64_t mode, int64_t slice_begin, int64_t slice_end,
                          bool inverse) {}

  virtual void operator()(Tensor x, const Tensor cos, const Tensor sin,
                          int64_t mode, int64_t slice_begin, int64_t slice_end,
                          bool inverse) const = 0;
};

}  // namespace infini::ops

#endif
