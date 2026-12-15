#ifndef INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_H_
#define INFINI_OPS_BASE_HC_COMBINE_WEIGHTED_H_

#include <cassert>
#include <cstddef>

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
                    size_t hc_count, Tensor out)
      : num_rows_{hyper_input.numel() / (hc_count * hidden_size)},
        hidden_size_{hidden_size},
        hc_count_{hc_count},
        hc_hidden_size_{hc_count * hidden_size},
        dtype_{hyper_input.dtype()} {
    assert(hyper_input.shape().back() == hc_hidden_size_);
    assert(block_output.shape().back() == hidden_size_);
    assert(injection_weight.shape().back() == hc_count);
    assert(out.shape() == hyper_input.shape());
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
