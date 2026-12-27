#pragma once

#include "operator.h"

namespace infini::ops {

// Single-query attention over paged KV. The left window excludes the current
// token, and context lengths include it. An optional sink contributes to
// the softmax denominator. Inverse RoPE on the result is an MLA extension.
class SingleQueryCachedKvAttn : public Operator<SingleQueryCachedKvAttn> {
 public:
  SingleQueryCachedKvAttn(Tensor q, Tensor k_cache, Tensor v_cache,
                          Tensor block_tables, Tensor context_lens,
                          int64_t windows_size_left, double softmax_scale,
                          std::optional<Tensor> learnable_sink,
                          const std::vector<double> inverse_frequencies,
                          Tensor out) {}

  virtual void operator()(Tensor q, Tensor k_cache, Tensor v_cache,
                          Tensor block_tables, Tensor context_lens,
                          int64_t windows_size_left, double softmax_scale,
                          std::optional<Tensor> learnable_sink,
                          const std::vector<double> inverse_frequencies,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
