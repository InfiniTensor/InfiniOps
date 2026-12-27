#pragma once

#include "operator.h"

namespace infini::ops {

// The vLLM paged compressor interface. Each state row holds KV followed by
// score + APE. A negative output slot permits a state update without emitting
// KV. cu_query_len groups packed query rows by request.
class FusedCompressSingleKv : public Operator<FusedCompressSingleKv> {
 public:
  FusedCompressSingleKv(Tensor kv, Tensor score, Tensor position, Tensor ape,
                        Tensor gamma, Tensor sin, Tensor cos,
                        std::optional<Tensor> hadamard_matrix,
                        Tensor slot_mapping, Tensor kv_cache,
                        std::optional<Tensor> kv_cache_scale, double eps,
                        bool overlap, bool rotate, Tensor state_cache,
                        std::optional<Tensor> state_bt, int64_t state_width,
                        int64_t state_block_size,
                        std::optional<Tensor> cu_query_len,
                        int64_t speculative_tokens) {}

  virtual void operator()(Tensor kv, Tensor score, Tensor position, Tensor ape,
                          Tensor gamma, Tensor sin, Tensor cos,
                          std::optional<Tensor> hadamard_matrix,
                          Tensor slot_mapping, Tensor kv_cache,
                          std::optional<Tensor> kv_cache_scale, double eps,
                          bool overlap, bool rotate, Tensor state_cache,
                          std::optional<Tensor> state_bt, int64_t state_width,
                          int64_t state_block_size,
                          std::optional<Tensor> cu_query_len,
                          int64_t speculative_tokens) const = 0;
};

}  // namespace infini::ops
