#ifndef INFINI_OPS_BASE_FP8_GEMM_H_
#define INFINI_OPS_BASE_FP8_GEMM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// E4M3 byte storage: a[M,K], b[N,K], F32 scales [M,ceil(K/128)] and
// [ceil(N/128),ceil(K/128)]. Computes a @ b.T into caller-owned BF16 out.
class Fp8Gemm : public Operator<Fp8Gemm> {
 public:
  Fp8Gemm(const Tensor a, const Tensor b, const Tensor a_scale,
          const Tensor b_scale, Tensor out) {
    assert(Valid(a, b, a_scale, b_scale, out));
  }

  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale, Tensor out) const = 0;

 protected:
  static bool Valid(const Tensor a, const Tensor b, const Tensor a_scale,
                    const Tensor b_scale, const Tensor out) {
    if (a.ndim() != 2 || b.ndim() != 2 || a.size(1) != b.size(1) ||
        b.size(0) == 0 || b.size(1) == 0)
      return false;
    const auto scale_k = (a.size(1) + 127) / 128;
    return a_scale.shape() == Tensor::Shape{a.size(0), scale_k} &&
           b_scale.shape() == Tensor::Shape{(b.size(0) + 127) / 128, scale_k} &&
           out.shape() == Tensor::Shape{a.size(0), b.size(0)} &&
           a.dtype() == DataType::kUInt8 && b.dtype() == DataType::kUInt8 &&
           a_scale.dtype() == DataType::kFloat32 &&
           b_scale.dtype() == DataType::kFloat32 &&
           out.dtype() == DataType::kBFloat16 && a.device() == b.device() &&
           a.device() == a_scale.device() && a.device() == b_scale.device() &&
           a.device() == out.device();
  }
};
}  // namespace infini::ops
#endif
