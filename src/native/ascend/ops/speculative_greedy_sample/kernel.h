#ifndef INFINI_OPS_ASCEND_SPECULATIVE_GREEDY_SAMPLE_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_GREEDY_SAMPLE_KERNEL_H_

#include <stdexcept>

#include "aclrtlaunch_speculative_greedy_sample.h"
#include "base/speculative_greedy_sample.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SpeculativeGreedySample, Device::Type::kAscend, 0>
    : public SpeculativeGreedySample {
 public:
  static bool supports(const Tensor draft, const Tensor target,
                       const Tensor bonus, Tensor tokens, Tensor valid_counts) {
    const auto device = draft.device();
    const auto requests = draft.numel();
    return device.type() == Device::Type::kAscend && requests > 0 &&
           is_vector(draft, device, DataType::kInt64, requests) &&
           is_vector(target, device, DataType::kInt64, requests) &&
           is_vector(bonus, device, DataType::kInt64, requests) &&
           is_vector(valid_counts, device, DataType::kInt32, requests) &&
           valid_counts.IsContiguous() && tokens.device() == device &&
           tokens.dtype() == DataType::kInt64 &&
           tokens.shape() == Tensor::Shape{requests, 2} &&
           tokens.IsContiguous();
  }

  Operator(const Tensor draft, const Tensor target, const Tensor bonus,
           Tensor tokens, Tensor valid_counts)
      : SpeculativeGreedySample(draft, target, bonus, tokens, valid_counts) {
    if (!supports(draft, target, bonus, tokens, valid_counts)) {
      throw std::invalid_argument(
          "unsupported Ascend speculative greedy sample");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor draft, const Tensor target, const Tensor bonus,
                  Tensor tokens, Tensor valid_counts) const override {
    ascend::CheckAcl(
        aclrtlaunch_speculative_greedy_sample(
            1, static_cast<aclrtStream>(stream_), tokens.data(),
            valid_counts.data(), const_cast<void*>(draft.data()),
            const_cast<void*>(target.data()), const_cast<void*>(bonus.data()),
            static_cast<int64_t>(draft.numel()), draft.strides()[0],
            target.strides()[0], bonus.strides()[0]),
        "Ascend speculative greedy sample");
  }

 private:
  static bool is_vector(const Tensor& tensor, Device device, DataType dtype,
                        size_t requests) {
    return tensor.device() == device && tensor.dtype() == dtype &&
           tensor.ndim() == 1 && tensor.numel() == requests &&
           tensor.strides()[0] > 0;
  }
};

}  // namespace infini::ops

#endif
