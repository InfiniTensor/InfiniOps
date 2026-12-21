#ifndef INFINI_OPS_BASE_MOE_GROUPED_MATMUL_H_
#define INFINI_OPS_BASE_MOE_GROUPED_MATMUL_H_

#define INFINI_OPS_HAS_MOE_GROUPED_MATMUL 1
#include <optional>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MoeGroupedMatmul : public Operator<MoeGroupedMatmul> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeGroupedMatmul(const Tensor x, const Tensor weight,
                   const std::optional<Tensor> weight_scale,
                   const std::optional<Tensor> per_token_scale,
                   const Tensor group_list, int64_t group_list_type,
                   Tensor out) {}

  virtual void operator()(const Tensor x, const Tensor weight,
                          const std::optional<Tensor> weight_scale,
                          const std::optional<Tensor> per_token_scale,
                          const Tensor group_list, int64_t group_list_type,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
