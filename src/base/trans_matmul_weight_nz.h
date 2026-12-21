#ifndef INFINI_OPS_BASE_TRANS_MATMUL_WEIGHT_NZ_H_
#define INFINI_OPS_BASE_TRANS_MATMUL_WEIGHT_NZ_H_

#include <infini/ops/grouped_weight_layout.h>

#include <algorithm>
#include <cassert>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Temporary compatibility operator for InfiniLM's Ascend NZ weight conversion.
// It is intentionally C++-only. Once TensorView distinguishes ND and NZ
// distributions, migrate this behavior to the general transpose-matmul path and
// remove this class.
class TransMatmulWeightNz : public Operator<TransMatmulWeightNz> {
 public:
  TransMatmulWeightNz(const Tensor input, Tensor output)
      : rows_{0}, columns_{0} {
    if (input.dtype() == DataType::kInt8 ||
        (input.dtype() == DataType::kBFloat16 && input.ndim() == 3)) {
      if (input.ndim() != 3 || output.ndim() != 5 ||
          output.dtype() != input.dtype() ||
          input.device() != output.device() || !input.IsContiguous() ||
          !output.IsContiguous() || input.data() == output.data()) {
        throw std::invalid_argument("invalid grouped packing operands");
      }
      const auto layout = input.dtype() == DataType::kInt8
                              ? PackedInt8ExpertShape
                              : PackedBf16ExpertShape;
      const auto shape = layout(input.device().type(), input.size(0),
                                input.size(1), input.size(2));
      if (shape.empty() ||
          !std::equal(shape.begin(), shape.end(), output.shape().begin()))
        throw std::invalid_argument("invalid grouped packing shape");
      return;
    }
    rows_ = input.size(0);
    columns_ = input.size(1);
    assert(input.ndim() == 2 && output.ndim() == 2 &&
           "operator `TransMatmulWeightNz` requires 2D tensors");
    assert(input.shape() == output.shape() &&
           "operator `TransMatmulWeightNz` input and output shapes differ");
    assert(input.dtype() == output.dtype() &&
           (input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16) &&
           "operator `TransMatmulWeightNz` supports fp16 or bf16 only");
    assert(input.stride(0) == static_cast<Tensor::Stride>(input.size(1)) &&
           input.stride(1) == 1 &&
           "operator `TransMatmulWeightNz` input must be contiguous");
    assert(output.stride(0) == static_cast<Tensor::Stride>(output.size(1)) &&
           output.stride(1) == 1 &&
           "operator `TransMatmulWeightNz` output must be contiguous");
    assert(rows_ % 16 == 0 && columns_ % 16 == 0 &&
           "operator `TransMatmulWeightNz` requires a 16-aligned shape");
  }

  virtual void operator()(const Tensor input, Tensor output) const = 0;

 protected:
  Tensor::Size rows_;
  Tensor::Size columns_;
};

}  // namespace infini::ops

#endif
