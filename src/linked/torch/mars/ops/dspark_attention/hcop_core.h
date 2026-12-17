#pragma once
#include "base/dspark_attention.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkAttention, Device::Type::kMars, 16> final
    : public DsparkAttention {
 public:
  using DsparkAttention::DsparkAttention;
  void operator()(const Tensor x, const Tensor table, const Tensor pos,
                  const std::vector<Tensor> weights, const int64_t ratio,
                  const int64_t window, const int64_t prefill,
                  const int64_t offset, const int64_t batch,
                  const int64_t length, const int64_t compact, Tensor out,
                  const std::vector<Tensor> cache) const override;
};
}  // namespace infini::ops
