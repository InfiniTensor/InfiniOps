#ifndef INFINI_OPS_BASE_SILU_AND_MUL_CLAMP_H_
#define INFINI_OPS_BASE_SILU_AND_MUL_CLAMP_H_

#include "operator.h"

namespace infini::ops {
// Packed [gate, up]; clamp and SwiGLU accumulate in FP32, then cast once.
class SiluAndMulClamp : public Operator<SiluAndMulClamp> {
 public:
  SiluAndMulClamp(const Tensor input, const float limit, Tensor out) {
    assert(input.ndim() >= 2 && input.ndim() == out.ndim());
    assert(input.dtype() == DataType::kBFloat16);
    assert(out.dtype() == DataType::kBFloat16 ||
           out.dtype() == DataType::kFloat32);
    assert(input.size(-1) == 2 * out.size(-1) && limit > 0);
    for (size_t i = 0; i + 1 < input.ndim(); ++i)
      assert(input.size(i) == out.size(i));
    assert(input.device() == out.device() && input.IsContiguous() &&
           out.IsContiguous());
  }
  virtual void operator()(const Tensor input, const float limit,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
