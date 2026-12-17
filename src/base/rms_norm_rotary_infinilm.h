#ifndef INFINI_OPS_BASE_RMS_NORM_ROTARY_INFINILM_H_
#define INFINI_OPS_BASE_RMS_NORM_ROTARY_INFINILM_H_

#include "operator.h"

namespace infini::ops {

// Normalize compressed rows in their input precision, rotate the trailing
// interleaved pairs, then round the result to BF16 for cache quantization.
class RmsNormRotaryInfinilm : public Operator<RmsNormRotaryInfinilm> {
 public:
  RmsNormRotaryInfinilm(const Tensor input, const Tensor weight,
                        const Tensor positions, const Tensor cache, float eps,
                        Tensor out) {
    assert(input.ndim() == 2 && out.shape() == input.shape());
    assert((input.dtype() == DataType::kFloat32 && input.size(1) == 128) ||
           (input.dtype() == DataType::kBFloat16 && input.size(1) == 512));
    assert(weight.shape() == Tensor::Shape{input.size(1)} &&
           weight.dtype() == input.dtype());
    assert(positions.numel() == input.size(0) &&
           positions.dtype() == DataType::kInt64);
    assert(cache.ndim() == 2 && cache.dtype() == DataType::kFloat32 &&
           cache.size(1) <= input.size(1) && cache.size(1) % 2 == 0);
    assert(out.dtype() == DataType::kBFloat16);
    for (const auto t : {input, weight, positions, cache, out})
      assert(t.device() == input.device() && t.IsContiguous());
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor positions, const Tensor cache, float eps,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
