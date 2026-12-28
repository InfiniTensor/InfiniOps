#pragma once
#include "attention.cuh"
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

namespace infini::ops::fi {
template <class Params, class T>
void schedule(Params &p, BatchAttention<T> a) {
  p.request_indices = a.request;
  p.qo_tile_indices = a.q_tile;
  p.kv_tile_indices = a.kv_tile;
  p.kv_chunk_size_ptr = a.chunk;
  p.padded_batch_size = a.blocks;
  p.o_indptr = a.q_ptr;
  p.block_valid_mask = a.valid;
}
} // namespace infini::ops::fi
