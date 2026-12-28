#pragma once
#include "attention.cuh"
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/decode.cuh>

namespace infini::ops::fi {
template <unsigned D, class T>
cudaError_t decode(cudaStream_t stream, DenseAttention<T> a) {
  using namespace flashinfer;
  using Variant = DefaultAttention<false, false, false, false>;
  SingleDecodeParams<T, T, T> params(
      a.query, a.key, a.value, a.out, nullptr, a.key_len, a.query_heads, a.kv_heads,
      QKVLayout::kNHD, D, -1, 0.f, a.scale, 1.f, 1.f);
  params.lse = a.log2_lse;
  // The single query occupies the last position, making both masks identical.
  return SingleDecodeWithKVCacheDispatched<D, PosEncodingMode::kNone, Variant>(
      params, nullptr, stream);
}
} // namespace infini::ops::fi
