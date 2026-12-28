#pragma once
#include "attention.cuh"
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/decode.cuh>

namespace infini::ops::fi {
template <unsigned D, class T>
cudaError_t paged_decode(cudaStream_t stream, PagedAttention<T> a) {
  using namespace flashinfer;
  using Variant = DefaultAttention<false, false, false, false>;
  paged_kv_t<T, int32_t> cache(a.kv_heads, a.page_size, D, a.rows, QKVLayout::kNHD,
                                a.keys, a.values, a.indices, a.indptr, a.last);
  BatchDecodeParams<T, T, T, int32_t> params(
      a.query, nullptr, cache, a.out, a.log2_lse, nullptr, a.query_heads,
      a.query_heads * D, D, -1, 0.f, a.scale, 1.f, 1.f);
  params.padded_batch_size = a.rows;
  params.request_indices = a.request;
  params.kv_tile_indices = a.tile;
  params.kv_chunk_size_ptr = a.chunk_size;
  return BatchDecodeWithPagedKVCacheDispatched<D, PosEncodingMode::kNone, Variant>(
      params, nullptr, nullptr, false, stream);
}
} // namespace infini::ops::fi
