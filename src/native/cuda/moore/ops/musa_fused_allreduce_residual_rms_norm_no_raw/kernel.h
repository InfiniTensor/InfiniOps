#pragma once
#include <cmath>
#include <stdexcept>

#include "base/musa_fused_allreduce_residual_rms_norm_no_raw.h"

namespace infini::ops {
namespace peer_rms {
void Launch(const void* input, const void* residual, const void* weight,
            float eps, Group group, size_t rows, void* output,
            void* residual_output, void* stream, void* tiles = nullptr);
}
template <>
class Operator<MusaFusedAllreduceResidualRmsNormNoRaw, Device::Type::kMoore>
    : public MusaFusedAllreduceResidualRmsNormNoRaw {
 public:
  using MusaFusedAllreduceResidualRmsNormNoRaw::
      MusaFusedAllreduceResidualRmsNormNoRaw;
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor input, const Tensor residual,
                       const Tensor weight, const float eps,
                       const int64_t comm_id, Tensor output,
                       Tensor residual_output) {
    for (const auto& t : {input, residual, weight, output, residual_output})
      if (t.device() != input.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kBFloat16)
        return false;
    return input.device().type() == Device::Type::kMoore && comm_id > 0 &&
           eps > 0 && std::isfinite(eps) && input.ndim() == 2 &&
           (input.size(0) == 16 || input.size(0) == 4) &&
           input.size(1) == 8192 && weight.shape() == Tensor::Shape{8192} &&
           residual.shape() == input.shape() &&
           output.shape() == input.shape() &&
           residual_output.shape() == input.shape();
  }

  void operator()(const Tensor input, const Tensor residual,
                  const Tensor weight, const float eps, const int64_t comm_id,
                  Tensor output, Tensor residual_output) const override {
    const auto group = Validate(input, residual, weight, eps, comm_id, output,
                                residual_output);
    peer_rms::Launch(input.data(), residual.data(), weight.data(), eps, group,
                     input.size(0), output.data(), residual_output.data(),
                     stream_);
  }

  static peer_rms::Group Validate(Tensor input, Tensor residual, Tensor weight,
                                  float eps, int64_t comm_id, Tensor output,
                                  Tensor residual_output) {
    if (!supports(input, residual, weight, eps, comm_id, output,
                  residual_output))
      throw std::invalid_argument("Unsupported peer RMS shape or dtype");
    const auto group = peer_rms::Lookup(comm_id, input.device());
    for (const auto& t : {input, residual, weight, output, residual_output})
      if (!t.data() || (reinterpret_cast<uintptr_t>(t.data()) & 15))
        throw std::invalid_argument("Unaligned peer RMS tensor");
    auto check = [](const Tensor a, const Tensor b) {
      const auto x = reinterpret_cast<uintptr_t>(a.data());
      const auto y = reinterpret_cast<uintptr_t>(b.data());
      if (x < y + b.numel() * kDataTypeToSize.at(b.dtype()) &&
          y < x + a.numel() * kDataTypeToSize.at(a.dtype()))
        throw std::invalid_argument("Overlapping peer RMS tensors");
    };
    for (const auto& t : {input, residual, weight, group.signals}) {
      check(output, t);
      check(residual_output, t);
    }
    for (const auto& t : {input, residual, weight}) check(group.signals, t);
    check(output, residual_output);
    return group;
  }
};
}  // namespace infini::ops
