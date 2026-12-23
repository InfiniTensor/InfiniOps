#ifndef INFINI_OPS_BASE_SMOOTH_QUANT_INT8_H_
#define INFINI_OPS_BASE_SMOOTH_QUANT_INT8_H_

#include "operator.h"

namespace infini::ops {

// Apply per-expert SmoothQuant and return signed INT8 rows and FP32 scales.
// Without offsets all rows belong to one expert. An optional limit enables
// SwiGLU over concatenated gate/up rows before quantization. Routing weights,
// when supplied, are folded into the output scales for the following GEMM.
class SmoothQuantInt8 : public Operator<SmoothQuantInt8> {
 public:
  SmoothQuantInt8(const Tensor input, const std::optional<Tensor> smooth,
                  const std::optional<Tensor> offsets,
                  const std::optional<double> swiglu_limit,
                  const std::optional<Tensor> row_weights, Tensor packed,
                  Tensor scales) {}
  virtual void operator()(const Tensor input,
                          const std::optional<Tensor> smooth,
                          const std::optional<Tensor> offsets,
                          const std::optional<double> swiglu_limit,
                          const std::optional<Tensor> row_weights,
                          Tensor packed, Tensor scales) const = 0;
};

}  // namespace infini::ops
#endif
