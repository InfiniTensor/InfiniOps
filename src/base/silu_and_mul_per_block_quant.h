#pragma once
#define INFINI_OPS_HAS_SILU_AND_MUL_PER_BLOCK_QUANT 1
#include "operator.h"
namespace infini::ops {
// vLLM silu_and_mul_per_block_quant with caller-allocated outputs.
// The optional bound belongs to the tensor group. See docs/moore-w8a8.md.
class SiluAndMulPerBlockQuant : public Operator<SiluAndMulPerBlockQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;
  SiluAndMulPerBlockQuant(const Tensor input,
                          const std::optional<Tensor> scale_ub,
                          int64_t group_size, DataType quant_dtype,
                          bool is_scale_transposed, Tensor output,
                          Tensor scales) {}
  virtual void operator()(const Tensor input,
                          const std::optional<Tensor> scale_ub,
                          int64_t group_size, DataType quant_dtype,
                          bool is_scale_transposed, Tensor output,
                          Tensor scales) const = 0;
};
}  // namespace infini::ops
