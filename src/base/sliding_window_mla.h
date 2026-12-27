#ifndef INFINI_OPS_BASE_SLIDING_WINDOW_MLA_H_
#define INFINI_OPS_BASE_SLIDING_WINDOW_MLA_H_

#include "operator.h"

namespace infini::ops {

// DeepSeek V4 sliding-window attention with a per-query-head sink and shared
// key/value latents. Positions are shared across the batch for a 1D tensor.
// With [batch, 1] query positions and no explicit key positions, each request
// supplies its own decode position. The KV rows after position + 1 are padding
// when the context is shorter than the fixed KV width. Without explicit
// key positions, queries are consecutive and the final Q and KV positions
// match. The trailing 2 * inverse_frequencies.size() output channels receive
// inverse interleaved RoPE. Q and KV are already rotated by the caller.
class SlidingWindowMla : public Operator<SlidingWindowMla> {
 public:
  SlidingWindowMla(const Tensor q, const Tensor kv, const Tensor attention_sink,
                   const Tensor query_positions,
                   const std::optional<Tensor> key_positions, int64_t window,
                   double softmax_scale,
                   const std::vector<double> inverse_frequencies, Tensor out) {}

  virtual void operator()(const Tensor q, const Tensor kv,
                          const Tensor attention_sink,
                          const Tensor query_positions,
                          const std::optional<Tensor> key_positions,
                          int64_t window, double softmax_scale,
                          const std::vector<double> inverse_frequencies,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
