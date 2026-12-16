#ifndef INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_H_
#define INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Hyper-connection combine: injects block output into hyper streams.
// out[i, hc*H + j] = hyper_input[i, hc*H + j] + block_output[i, j] *
// inj_weight[i, hc]
class HcCombineWeighted : public Operator<HcCombineWeighted> {
 public:
  HcCombineWeighted(const Tensor hyper_input, const Tensor block_output,
                    const Tensor injection_weight, size_t hidden_size,
                    size_t hc_count, Tensor out) {
    if (!hidden_size || !hc_count ||
        hc_count > std::numeric_limits<size_t>::max() / hidden_size ||
        !hyper_input.ndim())
      throw std::invalid_argument("Invalid HC dimensions");
    num_rows_ = hyper_input.numel() / (hc_count * hidden_size);
    hidden_size_ = hidden_size;
    hc_count_ = hc_count;
    hc_hidden_size_ = hc_count * hidden_size;
    dtype_ = hyper_input.dtype();
    if (!block_output.ndim() || !injection_weight.ndim() ||
        block_output.numel() != num_rows_ * hidden_size ||
        injection_weight.numel() != num_rows_ * hc_count)
      throw std::invalid_argument("HC row counts must match");
    for (const auto& t : {hyper_input, block_output, injection_weight, out})
      if (t.device() != hyper_input.device() || t.dtype() != dtype_ ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "Expected contiguous HC tensors with common device and dtype");
    if (!(hyper_input.shape().back() == hc_hidden_size_))
      throw std::invalid_argument("hc_combine_weighted: invalid hyper_input");
    if (!(block_output.shape().back() == hidden_size_))
      throw std::invalid_argument("hc_combine_weighted: invalid block_output");
    if (!(injection_weight.shape().back() == hc_count))
      throw std::invalid_argument(
          "hc_combine_weighted: invalid injection_weight");
    if (!(out.shape() == hyper_input.shape()))
      throw std::invalid_argument("hc_combine_weighted: invalid out");
  }

  // Scalars are part of the call signature as well, so generated Call
  // entries accept the same argument list InfiniLM submits.
  virtual void operator()(const Tensor hyper_input, const Tensor block_output,
                          const Tensor injection_weight, size_t hidden_size,
                          size_t hc_count, Tensor out) const = 0;

 protected:
  size_t num_rows_{0};
  size_t hidden_size_{0};
  size_t hc_count_{0};
  size_t hc_hidden_size_{0};
  DataType dtype_;
};

}  // namespace infini::ops
#endif
