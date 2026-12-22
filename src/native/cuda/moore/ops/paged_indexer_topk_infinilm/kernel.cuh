#ifndef INFINI_OPS_MOORE_PAGE_SELECT_CUH_
#define INFINI_OPS_MOORE_PAGE_SELECT_CUH_
#include "native/cuda/moore/ops/sparse_indexer_topk/kernel.cuh"

namespace infini::ops::moore_sparse_indexer_topk_detail {
// Each row corresponds to a single physical sequence. Input has two
// consecutive rows per sequence. A single-token decode skips the padded row.
// Output is already in 64-token compressed page order, using the original
// 256-owner layout and resolving equal scores by increasing position.
template <int Groups>
__global__ void PagedTop512(const float* logits, int stride, const int* starts,
                            const int* ends, int tokens, int* output) {
  const int row = blockIdx.x, src = row / tokens * 2 + row % tokens;
  const int first = starts[src], end = ends[src];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  int* out = output + row * 512;
  // Invalid ranges must not index the next sequence or overflow the
  // register-resident row. Mask the entire row before reading scores.
  if (first < 0 || end < first || end > stride || end - first > Groups * 256) {
    out[tid] = out[tid + 256] = -1;
    return;
  }
  const int len = end - first;
  if (len <= 512) {
    out[tid] = tid < len ? first + tid : -1;
    out[tid + 256] = tid + 256 < len ? first + tid + 256 : -1;
    return;
  }
  const float* scores = logits + src * stride + first;
  __shared__ uint32_t hist[kRadixHistGroups][kRadixBins];
  __shared__ uint32_t warp_sums[8];
  __shared__ RadixSelection sel;
  __shared__ uint32_t ties[Groups * 8];
  uint32_t keys[Groups];
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    const int pos = tid + 256 * j;
    keys[j] = pos < len ? score_key(score_bits(scores[pos])) : 0u;
  }
#pragma unroll
  for (int g = 0; g < kRadixHistGroups; ++g) hist[g][tid] = 0;
  __syncthreads();
  uint32_t prefix = 0, mask = 0, need = 512;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      const uint32_t key = keys[j];
      if ((key & mask) == prefix)
        atomicAdd(&hist[warp / 2][(key >> shift) & 255], 1u);
    }
    __syncthreads();
    radix_find_bin(hist, need, warp_sums, &sel);
    need -= sel.above;
    prefix |= sel.bin << shift;
    mask |= 255u << shift;
    // The whole boundary bin fits. Lower bits cannot affect the selected set.
    if (need == sel.in_bin) break;
  }
  uint32_t chosen = 0;
  if (need < sel.in_bin) {
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      const uint32_t votes = __ballot_sync(0xffffffffu, keys[j] == prefix);
      if (!lane) ties[j * 8 + warp] = votes;
    }
    __syncthreads();
    uint32_t prior = 0;
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      uint32_t rank = prior + __popc(ties[j * 8 + warp] & ((1u << lane) - 1));
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t n = __popc(ties[j * 8 + w]);
        if (w < warp) rank += n;
        prior += n;
      }
      if (keys[j] > prefix || (keys[j] == prefix && rank < need))
        chosen |= 1u << j;
    }
  } else {
#pragma unroll
    for (int j = 0; j < Groups; ++j)
      if (keys[j] >= prefix) chosen |= 1u << j;
  }
  const uint32_t owned = __popc(chosen);
  const uint32_t inclusive = warp_inclusive_sum(lane, owned);
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  int dest = inclusive - owned;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    if (w < warp) dest += warp_sums[w];
#pragma unroll
  for (int j = 0; j < Groups; ++j)
    if (chosen & (1u << j)) out[dest++] = first + tid + 256 * j;
}
}  // namespace infini::ops::moore_sparse_indexer_topk_detail
#endif
