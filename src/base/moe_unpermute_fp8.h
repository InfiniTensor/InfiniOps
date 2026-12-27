#ifndef INFINI_OPS_BASE_MOE_UNPERMUTE_FP8_H_
#define INFINI_OPS_BASE_MOE_UNPERMUTE_FP8_H_

#include <cassert>
#include <optional>

#include "operator.h"

namespace infini::ops {
// Inverse entries of -1 denote routes outside this rank's expert partition.
// Sum already weighted BF16 expert outputs in the order supplied by inverse.
// Accumulate in FP32, add the optional residual, then convert to the output
// dtype.
class MoeUnpermuteFp8 : public Operator<MoeUnpermuteFp8> {
 public:
  MoeUnpermuteFp8(const Tensor input, const Tensor inverse, Tensor out) {
    assert(input.ndim() == 2 && inverse.ndim() == 2);
    assert((out.shape() == Tensor::Shape{inverse.size(0), input.size(1)}));
    assert(input.dtype() == DataType::kBFloat16 &&
           inverse.dtype() == DataType::kInt32);
    assert(out.dtype() == DataType::kFloat32 ||
           out.dtype() == DataType::kBFloat16);
    for (const auto tensor : {input, inverse, out})
      assert(tensor.IsContiguous() && tensor.device() == input.device());
  }
  MoeUnpermuteFp8(const Tensor input, const Tensor inverse,
                  const std::optional<Tensor> residual, Tensor out)
      : MoeUnpermuteFp8{input, inverse, out} {
    if (residual) {
      assert(residual->shape() == out.shape() &&
             residual->dtype() == DataType::kBFloat16 &&
             residual->device() == input.device() && residual->IsContiguous());
    }
  }
  virtual void operator()(const Tensor input, const Tensor inverse,
                          Tensor out) const = 0;
  virtual void operator()(const Tensor input, const Tensor inverse,
                          const std::optional<Tensor> residual,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
