#ifndef INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_RMS_NORM_H_
#define INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_RMS_NORM_H_

#include <cassert>
#include <cstddef>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// HcCombineWeighted followed by GroupedRmsNorm on its result, in one launch:
//   combined[i, hc*H + j] = hyper_input[i, hc*H + j]
//                           + block_output[i, j] * inj_weight[i, hc]
//   normed[i, g*H + j]    = combined[i, g*H + j]
//                           * rsqrt(mean(combined[i, g*H:(g+1)*H]^2) + eps)
//                           * weight[g*H + j]
// `combined` is still written because it is the residual carried to the next
// block. Block size and the sum-of-squares order match GroupedRmsNorm, so the
// normed output is bit-identical to the two-kernel path.
class HcCombineWeightedRmsNorm : public Operator<HcCombineWeightedRmsNorm> {
 public:
  HcCombineWeightedRmsNorm(const Tensor hyper_input, const Tensor block_output,
                           const Tensor injection_weight, const Tensor weight,
                           size_t hidden_size, size_t hc_count, double eps,
                           Tensor combined, Tensor normed)
      : num_rows_{hyper_input.numel() / (hc_count * hidden_size)},
        hidden_size_{hidden_size},
        hc_count_{hc_count},
        hc_hidden_size_{hc_count * hidden_size},
        eps_{eps},
        dtype_{hyper_input.dtype()} {
    assert(hyper_input.shape().back() == hc_hidden_size_);
    assert(block_output.shape().back() == hidden_size_);
    assert(injection_weight.shape().back() == hc_count);
    if (weight.ndim() != 1 || weight.size(0) != hc_hidden_size_ ||
        weight.dtype() != dtype_) {
      throw std::invalid_argument(
          "HcCombineWeightedRmsNorm needs one weight per HC channel, matching "
          "input dtype");
    }
    assert(combined.shape() == hyper_input.shape());
    assert(normed.shape() == hyper_input.shape());
    assert(hyper_input.dtype() == block_output.dtype() &&
           hyper_input.dtype() == injection_weight.dtype() &&
           hyper_input.dtype() == combined.dtype() &&
           hyper_input.dtype() == normed.dtype());
    for (const auto& tensor : {hyper_input, block_output, injection_weight,
                               weight, combined, normed}) {
      assert(tensor.IsContiguous() && tensor.device() == hyper_input.device());
    }
  }

  virtual void operator()(const Tensor hyper_input, const Tensor block_output,
                          const Tensor injection_weight, const Tensor weight,
                          size_t hidden_size, size_t hc_count, double eps,
                          Tensor combined, Tensor normed) const = 0;

 protected:
  size_t num_rows_{0};
  size_t hidden_size_{0};
  size_t hc_count_{0};
  size_t hc_hidden_size_{0};
  double eps_{0.0};
  DataType dtype_;
};

}  // namespace infini::ops
#endif
