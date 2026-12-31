#pragma once
#include "attention.cuh"
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

namespace infini::ops::fi {
template <unsigned D, class T>
cudaError_t prefill(cudaStream_t stream, DenseAttention<T> a) {
  using namespace flashinfer;
  using Variant = DefaultAttention<false, false, false, false>;
  SinglePrefillParams<T, T, T> params(
      a.query, a.key, a.value, nullptr, a.out, a.log2_lse, nullptr, a.query_heads,
      a.kv_heads, a.query_len, a.key_len, a.query_heads * D, D, a.kv_heads * D,
      D, D, -1, 0.f, a.scale, 1.f, 1.f);
  if (a.causal)
    return SinglePrefillWithKVCacheDispatched<D, D, PosEncodingMode::kNone, false,
                                              MaskMode::kCausal, false, Variant>(params, nullptr, stream);
  return SinglePrefillWithKVCacheDispatched<D, D, PosEncodingMode::kNone, false,
                                            MaskMode::kNone, false, Variant>(params, nullptr, stream);
}
} // namespace infini::ops::fi
