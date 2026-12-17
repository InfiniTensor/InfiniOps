#ifndef INFINI_OPS_BASE_MOE_SILU_AND_MUL_QUANT_H_
#define INFINI_OPS_BASE_MOE_SILU_AND_MUL_QUANT_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Custom packed-expert operation: F32 clamp/SwiGLU/route weighting, then
// BF16 rounding and group-128 E4M3 quantization with power-of-two F32 scales.
// Sorted slots below `num_routes` identify valid rows. Padding below `total`
// becomes zero with unit scales; rows at or above `total` remain untouched.
class MoeSiluAndMulQuant : public Operator<MoeSiluAndMulQuant> {
 public:
  MoeSiluAndMulQuant(const Tensor input, const Tensor weights,
                     const Tensor sorted, const Tensor total,
                     const int64_t num_routes, const float limit, Tensor out,
                     Tensor scale) {
    assert(input.ndim() == 2 && input.size(1) > 0 && input.size(1) % 256 == 0);
    assert((weights.shape() == Tensor::Shape{input.size(0), 1}));
    assert((sorted.shape() == Tensor::Shape{input.size(0)}));
    assert(total.numel() == 1 && num_routes >= 0);
    assert((out.shape() == Tensor::Shape{input.size(0), input.size(1) / 2}));
    assert(
        (scale.shape() == Tensor::Shape{input.size(0), input.size(1) / 256}));
    assert(input.dtype() == DataType::kBFloat16);
    assert(weights.dtype() == DataType::kFloat32 &&
           scale.dtype() == DataType::kFloat32);
    assert(sorted.dtype() == DataType::kInt32 &&
           total.dtype() == DataType::kInt32);
    assert(out.dtype() == DataType::kUInt8);
    for (const auto tensor : {input, weights, sorted, total, out, scale})
      assert(tensor.device() == input.device() && tensor.IsContiguous());
  }

  virtual void operator()(const Tensor input, const Tensor weights,
                          const Tensor sorted, const Tensor total,
                          const int64_t num_routes, const float limit,
                          Tensor out, Tensor scale) const = 0;
};

}  // namespace infini::ops

#endif
