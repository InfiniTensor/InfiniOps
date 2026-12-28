#pragma once
#include "batch.cuh"

namespace infini::ops::fi {
template <unsigned D, class T>
cudaError_t ragged_prefill(cudaStream_t stream, BatchAttention<T> a) {
  using namespace flashinfer;
  using Variant = DefaultAttention<false, false, false, false>;
  BatchPrefillRaggedParams<T, T, T, int32_t> p(
      a.query, a.keys, a.values, nullptr, a.q_ptr, a.kv_ptr, nullptr, nullptr, nullptr,
      a.out, a.log2_lse, nullptr, a.query_heads, a.kv_heads, a.query_heads * D, D,
      a.kv_heads * D, D, -1, 0.f, a.scale, 1.f, 1.f);
  schedule(p, a);
  if (a.causal)
    return BatchPrefillWithRaggedKVCacheDispatched<query_tile, D, D, PosEncodingMode::kNone,
        false, MaskMode::kCausal, false, Variant>(p, nullptr, nullptr, false, stream);
  return BatchPrefillWithRaggedKVCacheDispatched<query_tile, D, D, PosEncodingMode::kNone,
      false, MaskMode::kNone, false, Variant>(p, nullptr, nullptr, false, stream);
}
} // namespace infini::ops::fi
