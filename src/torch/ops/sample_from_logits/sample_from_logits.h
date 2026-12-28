#ifndef INFINI_OPS_TORCH_SAMPLE_FROM_LOGITS_H_
#define INFINI_OPS_TORCH_SAMPLE_FROM_LOGITS_H_

#include "base/sample_from_logits.h"

namespace infini::ops {
template <Device::Type kDev>
class AtenSampleFromLogits : public SampleFromLogits {
 public:
  using SampleFromLogits::SampleFromLogits;
  void operator()(const Tensor logits, const Tensor top_k, const Tensor top_p,
                  const Tensor temperatures, const Tensor uniforms,
                  const std::optional<Tensor> indices, Tensor out,
                  std::optional<Tensor> scores,
                  std::optional<Tensor> candidate_ids) const override;
};

template <>
class Operator<SampleFromLogits, Device::Type::kHygon, 8>
    : public AtenSampleFromLogits<Device::Type::kHygon> {
 public:
  using AtenSampleFromLogits<Device::Type::kHygon>::AtenSampleFromLogits;
};

template <>
class Operator<SampleFromLogits, Device::Type::kNvidia, 8>
    : public AtenSampleFromLogits<Device::Type::kNvidia> {
 public:
  using AtenSampleFromLogits<Device::Type::kNvidia>::AtenSampleFromLogits;
};
}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_SAMPLE_FROM_LOGITS_H_
