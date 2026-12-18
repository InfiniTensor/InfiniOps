#ifndef INFINI_OPS_BASE_NPU_MOE_GATING_TOP_K_H_
#define INFINI_OPS_BASE_NPU_MOE_GATING_TOP_K_H_

#include "operator.h"

namespace infini::ops {

// Unbiased softmax routing. The implementation returns top-k weights in the
// input dtype and expert indices in int32. Scratch is FP32 with logits' shape.
class NpuMoeGatingTopK : public Operator<NpuMoeGatingTopK> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeGatingTopK(const Tensor logits, bool renormalize, Tensor weights,
                   Tensor experts, Tensor scratch) {}

  NpuMoeGatingTopK(const Tensor x, const int64_t k,
                   const std::optional<Tensor> bias,
                   const std::optional<Tensor> input_ids,
                   const std::optional<Tensor> tid2eid, const int64_t k_group,
                   const int64_t group_count, const int64_t group_select_mode,
                   const int64_t renorm, const int64_t norm_type,
                   const bool out_flag, const double routed_scaling_factor,
                   const double eps, Tensor weights, Tensor experts,
                   Tensor scratch) {}
  virtual void operator()(const Tensor x, const int64_t k,
                          const std::optional<Tensor> bias,
                          const std::optional<Tensor> input_ids,
                          const std::optional<Tensor> tid2eid,
                          const int64_t k_group, const int64_t group_count,
                          const int64_t group_select_mode, const int64_t renorm,
                          const int64_t norm_type, const bool out_flag,
                          const double routed_scaling_factor, const double eps,
                          Tensor weights, Tensor experts,
                          Tensor scratch) const = 0;

  virtual void operator()(const Tensor logits, bool renormalize, Tensor weights,
                          Tensor experts, Tensor scratch) const = 0;
};

}  // namespace infini::ops

#endif
