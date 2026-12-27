#ifndef INFINI_OPS_BASE_FP8_GROUPED_GEMM_H_
#define INFINI_OPS_BASE_FP8_GROUPED_GEMM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// E4M3 A[M,K], W[E,N,K], block-128 F32 scales. Each aligned 128-row
// segment belongs to one expert; output rows in -1 segments are unused.
class Fp8GroupedGemm : public Operator<Fp8GroupedGemm> {
 public:
  Fp8GroupedGemm(const Tensor a, const Tensor b, const Tensor a_scale,
                 const Tensor b_scale, const Tensor experts, Tensor out) {
    assert(a.ndim() == 2 && b.ndim() == 3 && a.size(1) == b.size(2));
    assert(a.size(0) % 128 == 0 && b.size(1) % 128 == 0 &&
           b.size(2) % 128 == 0);
    assert((a_scale.shape() == Tensor::Shape{a.size(0), a.size(1) / 128}));
    assert((b_scale.shape() ==
            Tensor::Shape{b.size(0), b.size(1) / 128, b.size(2) / 128}));
    assert((experts.shape() == Tensor::Shape{a.size(0)}));
    assert((out.shape() == Tensor::Shape{a.size(0), b.size(1)}));
    assert(a.dtype() == DataType::kUInt8 && b.dtype() == DataType::kUInt8);
    assert(a_scale.dtype() == DataType::kFloat32 &&
           b_scale.dtype() == DataType::kFloat32);
    assert(experts.dtype() == DataType::kInt32 &&
           out.dtype() == DataType::kBFloat16);
    for (const auto tensor : {a, b, a_scale, b_scale, experts, out})
      assert(tensor.device() == a.device() && tensor.IsContiguous());
  }
  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale, const Tensor experts,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
