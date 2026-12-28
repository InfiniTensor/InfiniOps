#pragma once
#include "batch.cuh"

namespace infini::ops::fi {
template <unsigned D, class T>
cudaError_t paged_prefill(cudaStream_t stream, BatchAttention<T> a) {
  using namespace flashinfer;
  using Variant = DefaultAttention<false, false, false, false>;
  paged_kv_t<T, int32_t> cache(a.kv_heads, a.page_size, D, a.rows, QKVLayout::kNHD,
                                a.keys, a.values, a.indices, a.kv_ptr, a.last);
  BatchPrefillPagedParams<T, T, T, int32_t> p(
      a.query, cache, nullptr, a.q_ptr, nullptr, nullptr, a.out, a.log2_lse, nullptr,
      a.query_heads, a.query_heads * D, D, -1, 0.f, a.scale, 1.f, 1.f);
  schedule(p, a);
  if (a.causal)
    return BatchPrefillWithPagedKVCacheDispatched<true, query_tile, D, D, PosEncodingMode::kNone,
        false, MaskMode::kCausal, false, Variant>(p, nullptr, nullptr, false, stream);
  return BatchPrefillWithPagedKVCacheDispatched<true, query_tile, D, D, PosEncodingMode::kNone,
      false, MaskMode::kNone, false, Variant>(p, nullptr, nullptr, false, stream);
}
} // namespace infini::ops::fi
