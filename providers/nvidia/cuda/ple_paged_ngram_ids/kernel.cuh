// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/ple_paged_ngram_ids/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::ple_paged_ngram_ids {

template <int kBlockSize>
__global__ void PlePagedNgramIdsKernel(
    int64_t* __restrict__ out, const int64_t* __restrict__ ids,
    const int64_t* __restrict__ history, const void* __restrict__ state_indices,
    bool indices_i64, int64_t pool, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ vocab_sizes,
    const int64_t* __restrict__ vocab_offsets, int64_t tokens, int64_t sequence,
    int64_t eos_token_id, int64_t ngram_size, int64_t heads_per_ngram) {
  const int64_t token =
      static_cast<int64_t>(blockIdx.x) * kBlockSize + threadIdx.x;
  if (token >= tokens) return;
  const int64_t request = token / sequence;
  const int64_t column = token - request * sequence;
  const int64_t slot =
      indices_i64 ? static_cast<const int64_t*>(state_indices)[request]
                  : static_cast<const int32_t*>(state_indices)[request];
  if (slot < 0 || slot >= pool) return;
  const int64_t width = ngram_size - 1;
  const int64_t* row = history + slot * width;
  int64_t context[8];
  context[0] = ids[token];
  for (int64_t shift = 1; shift < ngram_size; ++shift) {
    context[shift] = eos_token_id;
    if (column >= shift) {
      context[shift] = ids[token - shift];
    } else {
      context[shift] = row[width - shift + column];
    }
  }
  bool crossed_eos = false;
  for (int64_t shift = 1; shift < ngram_size; ++shift) {
    if (crossed_eos) context[shift] = eos_token_id;
    crossed_eos = crossed_eos || context[shift] == eos_token_id;
  }
  const int64_t ngram_heads = (ngram_size - 1) * heads_per_ngram;
  for (int64_t ngram = 2; ngram <= ngram_size; ++ngram) {
    std::uint64_t mixed = static_cast<std::uint64_t>(context[0]) *
                          static_cast<std::uint64_t>(multipliers[0]);
    for (int64_t index = 1; index < ngram; ++index) {
      mixed ^= static_cast<std::uint64_t>(context[index]) *
               static_cast<std::uint64_t>(multipliers[index]);
    }
    const int64_t base = (ngram - 2) * heads_per_ngram;
    for (int64_t head = 0; head < heads_per_ngram; ++head) {
      const int64_t index = base + head;
      const int64_t size = vocab_sizes[index];
      if (size <= 0) {
        out[token * ngram_heads + index] = -1;
        continue;
      }
      int64_t remainder = static_cast<int64_t>(mixed) % size;
      if (remainder < 0) remainder += size;
      out[token * ngram_heads + index] = remainder + vocab_offsets[index];
    }
  }
}

} // namespace infini::ops::nvidia::ple_paged_ngram_ids
