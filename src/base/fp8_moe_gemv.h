#ifndef INFINI_OPS_BASE_FP8_MOE_GEMV_H_
#define INFINI_OPS_BASE_FP8_MOE_GEMV_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Unpadded routed E4M3 GEMV. A is per token or per route; IDs select W[E,N,K].
// Both input and weight scales use the existing block-128 F32 convention.
class Fp8MoeGemv : public Operator<Fp8MoeGemv> {
 public:
  Fp8MoeGemv(const Tensor a, const Tensor b, const Tensor a_scale,
             const Tensor b_scale, const Tensor ids, Tensor out) {
    assert(a.ndim() == 2 && b.ndim() == 3 && ids.ndim() == 2);
    assert(a.size(1) == b.size(2) && b.size(1) % 128 == 0 &&
           b.size(2) % 128 == 0);
    assert(a.size(0) == ids.size(0) || a.size(0) == ids.numel());
    assert((a_scale.shape() == Tensor::Shape{a.size(0), a.size(1) / 128}));
    assert((b_scale.shape() ==
            Tensor::Shape{b.size(0), b.size(1) / 128, b.size(2) / 128}));
    assert((out.shape() == Tensor::Shape{ids.numel(), b.size(1)}));
    assert(a.dtype() == DataType::kUInt8 && b.dtype() == DataType::kUInt8);
    assert(a_scale.dtype() == DataType::kFloat32 &&
           b_scale.dtype() == DataType::kFloat32);
    assert(ids.dtype() == DataType::kInt32 &&
           out.dtype() == DataType::kBFloat16);
    for (const auto tensor : {a, b, a_scale, b_scale, ids, out})
      assert(tensor.device() == a.device() && tensor.IsContiguous());
  }
  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale, const Tensor ids,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
