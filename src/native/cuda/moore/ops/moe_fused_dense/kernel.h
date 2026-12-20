#ifndef INFINI_OPS_MOORE_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_MOORE_MOE_FUSED_DENSE_KERNEL_H_

#include "base/moe_fused_dense.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kMoore> : public MoeFusedDense {
 public:
  using MoeFusedDense::MoeFusedDense;

  bool capture_safe() const override;
  size_t workspace_size_in_bytes() const override;
  void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted, const Tensor experts,
                  const Tensor total, size_t block_size,
                  const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override;
};

}  // namespace infini::ops

#endif
