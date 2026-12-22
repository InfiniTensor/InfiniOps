#ifndef INFINI_OPS_BASE_GROUPED_INT8_SCALED_MM_H_
#define INFINI_OPS_BASE_GROUPED_INT8_SCALED_MM_H_

#include "operator.h"

namespace infini::ops {

// Multiply expert-contiguous rows of A by the corresponding [N,K] matrix in B.
// Expert offsets are a device-resident exclusive scan, length B.size(0) + 1.
// Entries must be nondecreasing and in [0, A.size(0)], with expert_offsets[0]
// == 0. An absent scan means group zero owns all rows. Scales are FP32 and
// indexed per A row and per [expert, B row]. The optional max_m bounds the
// number of rows assigned to a single expert.
class GroupedInt8ScaledMm : public Operator<GroupedInt8ScaledMm> {
 public:
  GroupedInt8ScaledMm(const Tensor a, const Tensor b, const Tensor a_scale,
                      const Tensor b_scale,
                      const std::optional<Tensor> expert_offsets, Tensor out) {}

  GroupedInt8ScaledMm(const Tensor a, const Tensor b, const Tensor a_scale,
                      const Tensor b_scale,
                      const std::optional<Tensor> expert_offsets,
                      const std::optional<int64_t> max_m, Tensor out) {}

  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale,
                          const std::optional<Tensor> expert_offsets,
                          Tensor out) const {
    (*this)(a, b, a_scale, b_scale, expert_offsets, std::nullopt, out);
  }

  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale,
                          const std::optional<Tensor> expert_offsets,
                          const std::optional<int64_t> max_m,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
