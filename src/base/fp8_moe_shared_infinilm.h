#ifndef INFINI_OPS_BASE_FP8_MOE_SHARED_INFINILM_H_
#define INFINI_OPS_BASE_FP8_MOE_SHARED_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Block-scaled FP8 gated experts. Output rows are in route order followed by
// one unweighted shared row per token, ready for the residual reduction.
// Each entry of `ids` must be in [0, experts).
class Fp8MoeSharedInfinilm : public Operator<Fp8MoeSharedInfinilm> {
 public:
  Fp8MoeSharedInfinilm(const Tensor x, const Tensor xs, const Tensor ids,
                       const Tensor weights, const Tensor up, const Tensor us,
                       const Tensor down, const Tensor ds,
                       const Tensor shared_up, const Tensor shared_us,
                       const Tensor shared_down, const Tensor shared_ds,
                       const float limit, Tensor out) {
    assert(x.ndim() == 2 && ids.ndim() == 2 && up.ndim() == 3);
    const auto tokens = x.size(0), hidden = x.size(1), mid = up.size(1) / 2;
    const auto experts = up.size(0);
    assert(experts && ids.size(1) && hidden && mid);
    assert(hidden % 128 == 0 && mid % 128 == 0);
    assert(ids.size(0) == tokens && weights.shape() == ids.shape());
    assert((xs.shape() == Tensor::Shape{tokens, hidden / 128}));
    assert((up.shape() == Tensor::Shape{experts, mid * 2, hidden}));
    assert((down.shape() == Tensor::Shape{experts, hidden, mid}));
    assert((us.shape() == Tensor::Shape{experts, mid * 2 / 128, hidden / 128}));
    assert((ds.shape() == Tensor::Shape{experts, hidden / 128, mid / 128}));
    assert((shared_up.shape() == Tensor::Shape{mid * 2, hidden}));
    assert((shared_down.shape() == Tensor::Shape{hidden, mid}));
    assert((shared_us.shape() == Tensor::Shape{mid * 2 / 128, hidden / 128}));
    assert((shared_ds.shape() == Tensor::Shape{hidden / 128, mid / 128}));
    assert((out.shape() == Tensor::Shape{ids.numel() + tokens, hidden}));
    for (const auto t : {x, up, down, shared_up, shared_down})
      assert(t.dtype() == DataType::kUInt8);
    for (const auto t : {xs, us, ds, shared_us, shared_ds, weights})
      assert(t.dtype() == DataType::kFloat32);
    assert(ids.dtype() == DataType::kInt32 &&
           out.dtype() == DataType::kBFloat16);
    for (const auto t : {x, xs, ids, weights, up, us, down, ds, shared_up,
                         shared_us, shared_down, shared_ds, out})
      assert(t.IsContiguous() && t.device() == x.device());
  }

  virtual void operator()(const Tensor x, const Tensor xs, const Tensor ids,
                          const Tensor weights, const Tensor up,
                          const Tensor us, const Tensor down, const Tensor ds,
                          const Tensor shared_up, const Tensor shared_us,
                          const Tensor shared_down, const Tensor shared_ds,
                          const float limit, Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
