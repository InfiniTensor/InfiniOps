#ifndef INFINI_OPS_BASE_MOE_DECODE_DENSE_H_
#define INFINI_OPS_BASE_MOE_DECODE_DENSE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "base/moe_compute_common.h"
#include "common/contract.h"
#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused MoE expert MLP for small token counts (decode).
//   act[t, r, i] = silu(x[t] . w13[e_r, i, :]) * (x[t] . w13[e_r, I + i, :])
//   out[t, h]    = sum_r topk_weights[t, r] * (w2[e_r, h, :] . act[t, r, :])
// with e_r = topk_ids[t, r]; routes outside [0, E) contribute nothing.
// w13 is [E, 2I, H] (gate rows first, then up rows) and w2 is [E, H, I],
// both row-major like the checkpoint. Scratch shape is [T, K, I].
class MoeDecodeDense : public Operator<MoeDecodeDense> {
 public:
  MoeDecodeDense(const Tensor hidden, const Tensor w13, const Tensor w2,
                 const Tensor topk_weights, const Tensor topk_ids, Tensor out)
      : metadata_{hidden, w13, w2, topk_weights, topk_ids, out} {
    if (hidden.ndim() != 2 || w13.ndim() != 3 || w2.ndim() != 3 ||
        topk_ids.ndim() != 2 || topk_weights.ndim() != 2)
      INFINI_OPS_INVALID("Invalid MoE ranks");
    const auto tokens = hidden.size(0), hidden_size = hidden.size(1);
    const auto experts = w13.size(0), intermediate = w2.size(2);
    const auto topk = topk_ids.size(1);
    if (!hidden.element_size() || !hidden_size || !intermediate || !topk ||
        intermediate > SIZE_MAX / 2 ||
        intermediate > SIZE_MAX / hidden.element_size() / topk ||
        tokens > SIZE_MAX / intermediate / topk / hidden.element_size())
      INFINI_OPS_INVALID("Invalid MoE dimensions");
    bytes_ = tokens * topk * intermediate * hidden.element_size();

    if (w13.size(1) != 2 * intermediate || w13.size(2) != hidden_size)
      INFINI_OPS_INVALID("Invalid MoeDecodeDense w13 shape");
    if (w2.size(0) != experts || w2.size(1) != hidden_size)
      INFINI_OPS_INVALID("Invalid MoeDecodeDense w2 shape");
    if (!(topk_weights.size(0) == tokens && topk_ids.size(0) == tokens &&
          topk_weights.size(1) == topk))
      INFINI_OPS_INVALID("Invalid MoeDecodeDense routing shape");
    if (!(out.ndim() == 2 && out.size(0) == tokens &&
          out.size(1) == hidden_size))
      INFINI_OPS_INVALID("Invalid MoeDecodeDense output shape");

    if (!(hidden.dtype() == w13.dtype() && hidden.dtype() == w2.dtype() &&
          hidden.dtype() == out.dtype()))
      INFINI_OPS_INVALID("Invalid MoeDecodeDense activation or weight dtype");
    if (topk_weights.dtype() != DataType::kFloat32)
      INFINI_OPS_INVALID("Invalid MoeDecodeDense routing weight dtype");
    if (topk_ids.dtype() != DataType::kInt32)
      INFINI_OPS_INVALID("Invalid MoeDecodeDense expert ID dtype");
    for (const auto& tensor : {out, hidden, w13, w2, topk_weights, topk_ids}) {
      if (!(tensor.device() == hidden.device() && tensor.IsContiguous()))
        INFINI_OPS_INVALID("Invalid MoeDecodeDense device or layout");
    }
  }

  size_t workspace_size_in_bytes() const override { return bytes_; }

  virtual void operator()(const Tensor hidden, const Tensor w13,
                          const Tensor w2, const Tensor topk_weights,
                          const Tensor topk_ids, Tensor out) const = 0;

 protected:
  void Invocation(const Tensor hidden, const Tensor w13, const Tensor w2,
                  const Tensor topk_weights, const Tensor topk_ids,
                  Tensor out) const {
    moe_detail::Same(metadata_, {hidden, w13, w2, topk_weights, topk_ids, out});
  }

 private:
  std::vector<Tensor> metadata_;
  size_t bytes_;
};

}  // namespace infini::ops
#endif
