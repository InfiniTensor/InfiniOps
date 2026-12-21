#ifndef INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_

#include "base/moe_fused_dense.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kMars> : public MoeFusedDense {
 public:
  using MoeFusedDense::MoeFusedDense;
  static bool supports(Tensor output, const Tensor hidden, const Tensor w13,
                       const Tensor w2, const Tensor weights, const Tensor ids,
                       const Tensor sorted, const Tensor experts,
                       const Tensor total, size_t block_size,
                       const std::optional<Tensor> bias1 = std::nullopt,
                       const std::optional<Tensor> bias2 = std::nullopt) {
    return !bias1 && !bias2 && hidden.dtype() == DataType::kBFloat16 &&
           MoeFusedDense::supports(output, hidden, w13, w2, weights, ids,
                                   sorted, experts, total, block_size, bias1,
                                   bias2) &&
           w13.size(0) <= 1023 && ids.size(1) <= w13.size(0) &&
           hidden.size(1) % 64 == 0 && w2.size(2) % 64 == 0 &&
           hidden.size(1) <= 65536 && w2.size(2) <= 65536;
  }
  bool capture_safe() const override { return true; }

  size_t workspace_size_in_bytes() const override;
  void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted, const Tensor experts, const Tensor total,
                  size_t block_size, const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override;
};

}  // namespace infini::ops

#endif
