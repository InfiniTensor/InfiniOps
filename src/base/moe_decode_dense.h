#ifndef INFINI_OPS_BASE_MOE_DECODE_DENSE_H_
#define INFINI_OPS_BASE_MOE_DECODE_DENSE_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused MoE expert MLP for small token counts (decode).
//   act[t, r, i] = silu(x[t] . w13[e_r, i, :]) * (x[t] . w13[e_r, I + i, :])
//   out[t, h]    = sum_r topk_weights[t, r] * (w2[e_r, h, :] . act[t, r, :])
// with e_r = topk_ids[t, r]; routes outside [0, E) contribute nothing.
// w13 is [E, 2I, H] (gate rows first, then up rows) and w2 is [E, H, I],
// both row-major like the checkpoint. act is caller-owned scratch [T, K, I].
// hidden and intermediate must be multiples of 256.
class MoeDecodeDense : public Operator<MoeDecodeDense> {
 public:
  MoeDecodeDense(Tensor out, const Tensor hidden, const Tensor w13,
                 const Tensor w2, const Tensor topk_weights,
                 const Tensor topk_ids, Tensor act) {
    const auto tokens = hidden.size(0), hidden_size = hidden.size(1);
    const auto experts = w13.size(0), intermediate = w2.size(2);
    const auto topk = topk_ids.size(1);
    assert(hidden.ndim() == 2 && w13.ndim() == 3 && w2.ndim() == 3 &&
           topk_weights.ndim() == 2 && topk_ids.ndim() == 2);
    assert(hidden_size != 0 && hidden_size % 256 == 0);
    assert(intermediate != 0 && intermediate % 256 == 0);
    assert(w13.size(1) == 2 * intermediate && w13.size(2) == hidden_size);
    assert(w2.size(0) == experts && w2.size(1) == hidden_size);
    assert(topk_weights.size(0) == tokens && topk_ids.size(0) == tokens &&
           topk_weights.size(1) == topk);
    assert(out.ndim() == 2 && out.size(0) == tokens &&
           out.size(1) == hidden_size);
    assert(act.ndim() == 3 && act.size(0) == tokens && act.size(1) == topk &&
           act.size(2) == intermediate);
    assert(hidden.dtype() == w13.dtype() && hidden.dtype() == w2.dtype() &&
           hidden.dtype() == out.dtype() && hidden.dtype() == act.dtype());
    assert(topk_weights.dtype() == DataType::kFloat32);
    assert(topk_ids.dtype() == DataType::kInt32);
    for (const auto& tensor :
         {out, hidden, w13, w2, topk_weights, topk_ids, act}) {
      assert(tensor.device() == hidden.device() && tensor.IsContiguous());
    }
  }

  virtual void operator()(Tensor out, const Tensor hidden, const Tensor w13,
                          const Tensor w2, const Tensor topk_weights,
                          const Tensor topk_ids, Tensor act) const = 0;
};

}  // namespace infini::ops
#endif
