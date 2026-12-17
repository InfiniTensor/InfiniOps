#ifndef INFINI_OPS_BASE_ROTARY_EMBEDDING_QUANT_H_
#define INFINI_OPS_BASE_ROTARY_EMBEDDING_QUANT_H_

#include "operator.h"

namespace infini::ops {
// RoPE in FP32, then E4M3 block quantization with power-of-two F32 scales.
// BF16 input [T,H,D]; caller-owned group-major bytes [G,T,H/G*D] and
// scales [G,T,H/G*D/group_size]. The minimum scale before rounding is 1e-10.
class RotaryEmbeddingQuant : public Operator<RotaryEmbeddingQuant> {
 public:
  RotaryEmbeddingQuant(const Tensor positions, const Tensor input,
                       const Tensor cos_sin_cache,
                       const int64_t rope_dim_offset, const bool is_neox,
                       const bool inverse, const int64_t group_size, Tensor out,
                       Tensor scale) {
    assert(input.ndim() == 3 && out.ndim() == 3);
    const auto t = input.size(0), h = input.size(1), d = input.size(2);
    const auto groups = out.size(0);
    assert(groups > 0 && h > 0 && h % groups == 0 && d > 0);
    assert((group_size == 64 || group_size == 128) && d % group_size == 0);
    assert(cos_sin_cache.ndim() == 2 && cos_sin_cache.size(1) % 2 == 0);
    assert(rope_dim_offset >= 0 &&
           rope_dim_offset + cos_sin_cache.size(1) <= d);
    assert(positions.shape() == Tensor::Shape{t});
    assert((out.shape() == Tensor::Shape{groups, t, h / groups * d}));
    assert((scale.shape() ==
            Tensor::Shape{groups, t, h / groups * d / group_size}));
    assert(input.dtype() == DataType::kBFloat16 &&
           positions.dtype() == DataType::kInt64 &&
           cos_sin_cache.dtype() == DataType::kFloat32 &&
           out.dtype() == DataType::kUInt8 &&
           scale.dtype() == DataType::kFloat32);
    for (const auto tensor : {positions, input, cos_sin_cache, out, scale}) {
      assert(tensor.device() == input.device() && tensor.IsContiguous());
    }
  }
  virtual void operator()(const Tensor positions, const Tensor input,
                          const Tensor cos_sin_cache,
                          const int64_t rope_dim_offset, const bool is_neox,
                          const bool inverse, const int64_t group_size,
                          Tensor out, Tensor scale) const = 0;
};
}  // namespace infini::ops
#endif
