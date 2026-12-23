#ifndef INFINI_OPS_BASE_TOPK_SOFTPLUS_SQRT_FP8_H_
#define INFINI_OPS_BASE_TOPK_SOFTPLUS_SQRT_FP8_H_

#include <cassert>
#include <optional>

#include "operator.h"

namespace infini::ops {
// Bias affects selection only. Hash routing preserves the table order.
// Weights are normalized over the selected experts, then multiplied by scale.
// Inputs and caller-owned outputs must not overlap. Hash IDs must be in range.
class TopkSoftplusSqrtFp8 : public Operator<TopkSoftplusSqrtFp8> {
 public:
  TopkSoftplusSqrtFp8(const Tensor logits, const std::optional<Tensor> bias,
                      const std::optional<Tensor> input_ids,
                      const std::optional<Tensor> table, const float scale,
                      Tensor weights, Tensor indices) {
    assert(logits.ndim() == 2 && weights.ndim() == 2);
    assert(indices.shape() == weights.shape());
    assert(weights.size(0) == logits.size(0));
    assert(weights.size(1) > 0 && weights.size(1) <= logits.size(1));
    assert(input_ids.has_value() == table.has_value());
    assert(logits.device() == weights.device() &&
           logits.device() == indices.device());
    if (bias)
      assert(bias->ndim() == 1 && bias->size(0) == logits.size(1) &&
             bias->device() == logits.device());
    if (table) {
      assert(input_ids->ndim() == 1 && input_ids->size(0) == logits.size(0));
      assert(table->ndim() == 2 && table->size(1) == weights.size(1));
      assert(input_ids->device() == logits.device() &&
             table->device() == logits.device());
    }
  }
  virtual void operator()(const Tensor logits, const std::optional<Tensor> bias,
                          const std::optional<Tensor> input_ids,
                          const std::optional<Tensor> table, const float scale,
                          Tensor weights, Tensor indices) const = 0;
};
}  // namespace infini::ops
#endif
