#ifndef INFINI_OPS_BASE_MOE_APPEND_SHARED_ROUTE_H_
#define INFINI_OPS_BASE_MOE_APPEND_SHARED_ROUTE_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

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
    if (topk_weights.ndim() != 2 || (topk_ids.dtype() != DataType::kInt32 &&
                                     topk_ids.dtype() != DataType::kInt64))
      throw std::invalid_argument("Expected 2D weights and int32/int64 IDs");
    const auto tokens = topk_weights.size(0);
    const auto topk = topk_weights.size(1);
    if (!(topk_weights.ndim() == 2 &&
          topk_weights.dtype() == DataType::kFloat32))
      throw std::invalid_argument(
          "moe_append_shared_route: invalid topk_weights");
    if (!(topk_ids.ndim() == 2 && topk_ids.size(0) == tokens &&
          topk_ids.size(1) == topk))
      throw std::invalid_argument("moe_append_shared_route: invalid topk_ids");
    if (!(shared_weight.numel() == tokens))
      throw std::invalid_argument(
          "moe_append_shared_route: invalid shared_weight");
    if (!(out_weights.ndim() == 2 && out_weights.size(0) == tokens &&
          out_weights.size(1) == topk + 1 &&
          out_weights.dtype() == DataType::kFloat32))
      throw std::invalid_argument(
          "moe_append_shared_route: invalid out_weights");
    if (!(out_ids.ndim() == 2 && out_ids.size(0) == tokens &&
          out_ids.size(1) == topk + 1 && out_ids.dtype() == topk_ids.dtype()))
      throw std::invalid_argument("moe_append_shared_route: invalid out_ids");
    for (const auto& tensor :
         {topk_weights, topk_ids, shared_weight, out_weights, out_ids}) {
      if (!(tensor.device() == topk_weights.device() && tensor.IsContiguous()))
        throw std::invalid_argument("moe_append_shared_route: invalid tensor");
    }
  }

  virtual void operator()(const Tensor topk_weights, const Tensor topk_ids,
                          const Tensor shared_weight, int64_t shared_expert,
                          Tensor out_weights, Tensor out_ids) const = 0;
};

}  // namespace infini::ops
#endif
