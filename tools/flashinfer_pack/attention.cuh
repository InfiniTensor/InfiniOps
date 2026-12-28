#pragma once

// Heavy SDK templates live in separate TUs per dtype and head dimension.
// The ABI transports only non-owning contiguous NHD views on the current stream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace infini::ops::fi {
template <class T> struct DenseAttention {
  T *query, *key, *value, *out;
  float *log2_lse;
  uint32_t query_len, key_len, query_heads, kv_heads;
  float scale;
  bool causal;
};

template <unsigned D, class T>
cudaError_t decode(cudaStream_t stream, DenseAttention<T> args);
template <unsigned D, class T>
cudaError_t prefill(cudaStream_t stream, DenseAttention<T> args);

template <class T> struct PagedAttention {
  T *query, *keys, *values, *out;
  float *log2_lse;
  int32_t *indices, *indptr, *last, *request, *tile, *chunk_size;
  uint32_t rows, page_size, query_heads, kv_heads;
  float scale;
};

template <unsigned D, class T>
cudaError_t paged_decode(cudaStream_t stream, PagedAttention<T> args);

inline constexpr unsigned query_tile = 64;
template <class T> struct BatchAttention {
  T *query, *keys, *values, *out;
  float *log2_lse;
  int32_t *q_ptr, *kv_ptr, *indices, *last;
  int32_t *request, *q_tile, *kv_tile, *chunk;
  bool *valid;
  uint32_t blocks, rows, page_size, query_heads, kv_heads;
  float scale;
  bool causal;
};

template <unsigned D, class T>
cudaError_t paged_prefill(cudaStream_t stream, BatchAttention<T> args);
template <unsigned D, class T>
cudaError_t ragged_prefill(cudaStream_t stream, BatchAttention<T> args);
} // namespace infini::ops::fi
