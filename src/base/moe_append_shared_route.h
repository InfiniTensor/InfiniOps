#ifndef INFINI_OPS_BASE_MOE_APPEND_SHARED_ROUTE_H_
#define INFINI_OPS_BASE_MOE_APPEND_SHARED_ROUTE_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Appends an always-selected expert to a MoE routing table:
//   out_weights[t, 0:k] = topk_weights[t, :], out_weights[t, k] =
//   shared_weight[t] out_ids[t, 0:k]    = topk_ids[t, :],      out_ids[t, k] =
//   shared_expert
// A caller folds a shared expert into the routed experts this way: the expert
// is selected for every token with the weight the caller computed.
class MoeAppendSharedRoute : public Operator<MoeAppendSharedRoute> {
 public:
  MoeAppendSharedRoute(const Tensor topk_weights, const Tensor topk_ids,
                       const Tensor shared_weight, int64_t shared_expert,
                       Tensor out_weights, Tensor out_ids) {
    const auto tokens = topk_weights.size(0);
    const auto topk = topk_weights.size(1);
    assert(topk_weights.ndim() == 2 &&
           topk_weights.dtype() == DataType::kFloat32);
    assert(topk_ids.ndim() == 2 && topk_ids.size(0) == tokens &&
           topk_ids.size(1) == topk);
    assert(shared_weight.numel() == tokens);
    assert(out_weights.ndim() == 2 && out_weights.size(0) == tokens &&
           out_weights.size(1) == topk + 1 &&
           out_weights.dtype() == DataType::kFloat32);
    assert(out_ids.ndim() == 2 && out_ids.size(0) == tokens &&
           out_ids.size(1) == topk + 1 && out_ids.dtype() == topk_ids.dtype());
    for (const auto& tensor :
         {topk_weights, topk_ids, shared_weight, out_weights, out_ids}) {
      assert(tensor.device() == topk_weights.device() && tensor.IsContiguous());
    }
  }

  virtual void operator()(const Tensor topk_weights, const Tensor topk_ids,
                          const Tensor shared_weight, int64_t shared_expert,
                          Tensor out_weights, Tensor out_ids) const = 0;
};

}  // namespace infini::ops
#endif
