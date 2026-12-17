// SPDX-License-Identifier: Apache-2.0
// Adapted from MooreThreads/vllm-musa
// bcf809f97acc40abb5d23b79b3bae0e1ea33259b,
// csrc/musa/attention/deepseek_v4_sparse_indexer_topk.mu.
#ifndef INFINI_OPS_MOORE_SPARSE_INDEXER_TOPK_KERNEL_CUH_
#define INFINI_OPS_MOORE_SPARSE_INDEXER_TOPK_KERNEL_CUH_

#include <musa_fp16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace infini::ops {
namespace moore_sparse_indexer_topk_detail {
constexpr int kThreads = 256;
template <typename OutT>
__device__ __forceinline__ void fill_all_indices(
    OutT* __restrict__ topk_indices, int64_t topk_stride0, int64_t topk_stride1,
    int64_t row, int64_t row_len, int64_t topk) {
  for (int64_t rank = threadIdx.x; rank < topk; rank += blockDim.x) {
    topk_indices[row * topk_stride0 + rank * topk_stride1] =
        static_cast<OutT>(rank < row_len ? rank : -1);
  }
}

// Decode top-k: a coarse histogram on the fp16 top byte finds the threshold
// bin, whose candidates are staged in shared memory for an exact 32-bit radix
// select.  Rows whose threshold bin overflows the stage stream from global
// memory instead.  The output (set and order) matches the shared
// sparse_indexer_topk_decode: NaN ranks lowest, signed zeros are equal, and
// exact ties resolve to the lowest positions.
constexpr int kRadixThreads = 512;
constexpr int kRadixWarps = kRadixThreads / 32;
constexpr int kRadixBins = 256;
constexpr int kRadixHistGroups = 4;
constexpr int kRadixCandidates = 4096;
constexpr int kRadixTies = 512;
static_assert(kRadixThreads == 2 * kThreads,
              "two radix threads per sparse_indexer_topk_kernel output owner");

// Integer normalization stays exact under -ffast-math/-fno-signed-zeros.
__device__ __forceinline__ uint32_t score_bits(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude > 0x7F800000U) {
    return 0xFF800000U;
  }
  return magnitude == 0U ? 0U : bits;
}

__device__ __forceinline__ uint32_t score_key(uint32_t bits) {
  return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

// Rounding to fp16 is monotonic, so a higher coarse bin is a strictly larger
// score.
__device__ __forceinline__ uint32_t coarse_score_bin(uint32_t bits) {
  const uint16_t half_bits =
      __half_as_ushort(__float2half_rn(__uint_as_float(bits)));
  const uint16_t key = (half_bits & 0x8000U)
                           ? static_cast<uint16_t>(~half_bits)
                           : static_cast<uint16_t>(half_bits | 0x8000U);
  return static_cast<uint32_t>(key >> 8);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane,
                                                       uint32_t value) {
#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFU, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

struct RadixSelection {
  uint32_t bin;
  uint32_t above;
  uint32_t in_bin;
};

// Merge the group histograms, clear them for the next round, and publish the
// unique bin b with #(bin > b) < need <= #(bin >= b).
__device__ __forceinline__ void radix_find_bin(
    uint32_t (*__restrict__ hist)[kRadixBins], uint32_t need,
    uint32_t* __restrict__ warp_sums, RadixSelection* __restrict__ selection) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  uint32_t count = 0;
  uint32_t inclusive = 0;
  if (tid < kRadixBins) {
#pragma unroll
    for (int group = 0; group < kRadixHistGroups; ++group) {
      count += hist[group][tid];
      hist[group][tid] = 0;
    }
    inclusive = warp_inclusive_sum(lane, count);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid < kRadixBins) {
    uint32_t total = 0;
    uint32_t before = 0;
#pragma unroll
    for (uint32_t warp = 0; warp < kRadixBins / 32; ++warp) {
      const uint32_t part = warp_sums[warp];
      total += part;
      before += warp < (tid >> 5) ? part : 0U;
    }
    const uint32_t at_or_above = total - (before + inclusive) + count;
    const uint32_t above = at_or_above - count;
    if (at_or_above >= need && above < need) {
      selection->bin = tid;
      selection->above = above;
      selection->in_bin = count;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ int64_t LoadRowBound(const void* bounds,
                                                int64_t index, bool wide) {
  return wide ? static_cast<const int64_t*>(bounds)[index]
              : static_cast<const int32_t*>(bounds)[index];
}

template <typename OutT>
__global__ void sparse_indexer_topk_radix_kernel(
    const float* __restrict__ logits, int64_t logits_stride0,
    int64_t logits_stride1, int64_t columns, OutT* __restrict__ topk_indices,
    int64_t topk_stride0, int64_t topk_stride1, int64_t rows, int64_t topk,
    const void* starts, int64_t starts_stride, bool starts_wide,
    const void* ends, int64_t ends_stride, bool ends_wide) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  __shared__ uint32_t hist[kRadixHistGroups][kRadixBins];
  __shared__ uint32_t warp_sums[kRadixWarps];
  __shared__ uint32_t cand_keys[kRadixCandidates];
  __shared__ int32_t cand_pos[kRadixCandidates];
  __shared__ int32_t tie_pos[kRadixTies];
  __shared__ uint32_t thread_counts[kRadixThreads];
  __shared__ uint32_t owner_counts[kThreads];
  __shared__ RadixSelection selection;
  __shared__ uint32_t s_num_cand;
  __shared__ uint32_t s_num_ties;
  __shared__ int64_t s_cutoff;

  const int tid = threadIdx.x;
  const auto start = LoadRowBound(starts, row * starts_stride, starts_wide);
  const auto end = LoadRowBound(ends, row * ends_stride, ends_wide);
  const int64_t first = max(int64_t{0}, min(start, columns));
  const int64_t row_len = max(int64_t{0}, min(end, columns) - first);
  if (row_len <= topk) {
    fill_all_indices(topk_indices, topk_stride0, topk_stride1, row, row_len,
                     topk);
    return;
  }

  const float* row_logits =
      logits + row * logits_stride0 + first * logits_stride1;
  const int group = tid / (kRadixThreads / kRadixHistGroups);
  for (int i = tid; i < kRadixHistGroups * kRadixBins; i += kRadixThreads) {
    hist[i / kRadixBins][i % kRadixBins] = 0;
  }
  if (tid == 0) {
    s_num_cand = 0;
    s_num_ties = 0;
    s_cutoff = INT64_MAX;
  }
  __syncthreads();

  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    atomicAdd(&hist[group][coarse_score_bin(bits)], 1U);
  }
  __syncthreads();
  uint32_t need = static_cast<uint32_t>(topk);
  radix_find_bin(hist, need, warp_sums, &selection);
  const uint32_t coarse_bin = selection.bin;
  need -= selection.above;

  // Stage the threshold-bin candidates; count this thread's sure selections.
  uint32_t selected = 0;
  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    const uint32_t bin = coarse_score_bin(bits);
    if (bin > coarse_bin) {
      ++selected;
    } else if (bin == coarse_bin) {
      const uint32_t slot = atomicAdd(&s_num_cand, 1U);
      if (slot < kRadixCandidates) {
        cand_keys[slot] = score_key(bits);
        cand_pos[slot] = static_cast<int32_t>(pos);
      }
    }
  }
  thread_counts[tid] = selected;
  __syncthreads();
  const uint32_t num_cand = s_num_cand;
  const bool staged = num_cand <= static_cast<uint32_t>(kRadixCandidates);

  uint32_t prefix = 0U;
  uint32_t prefix_mask = 0U;
  uint32_t num_ties = 0U;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (staged) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        const uint32_t key = cand_keys[i];
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    } else {
      for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
        const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
        const uint32_t key = score_key(bits);
        if (coarse_score_bin(bits) == coarse_bin &&
            (key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    }
    __syncthreads();
    radix_find_bin(hist, need, warp_sums, &selection);
    prefix |= selection.bin << shift;
    prefix_mask |= 0xFFU << shift;
    need -= selection.above;
    num_ties = selection.in_bin;
  }
  const uint32_t threshold = prefix;
  const uint32_t ties_needed = need;

  if (ties_needed < num_ties) {
    if (staged && num_ties <= static_cast<uint32_t>(kRadixTies)) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        if (cand_keys[i] == threshold) {
          tie_pos[atomicAdd(&s_num_ties, 1U)] = cand_pos[i];
        }
      }
      __syncthreads();
      for (uint32_t i = tid; i < num_ties; i += kRadixThreads) {
        const int32_t pos = tie_pos[i];
        uint32_t rank = 0;
        for (uint32_t j = 0; j < num_ties; ++j) {
          rank += tie_pos[j] < pos ? 1U : 0U;
        }
        if (rank + 1 == ties_needed) {
          s_cutoff = pos;
        }
      }
    } else if (tid == 0) {
      uint32_t remaining = ties_needed;
      int64_t cutoff = -1;
      for (int64_t pos = 0; pos < row_len && remaining > 0; ++pos) {
        if (score_key(score_bits(row_logits[pos * logits_stride1])) ==
            threshold) {
          cutoff = pos;
          --remaining;
        }
      }
      s_cutoff = cutoff;
    }
    __syncthreads();
  }
  const int64_t cutoff = s_cutoff;

  // Emit sparse_indexer_topk_kernel's order: kThreads owners, owner =
  // pos % kThreads, each writing its selected positions in ascending order.
  if (!staged) {
    for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
      const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
      const uint32_t key = score_key(bits);
      if (coarse_score_bin(bits) == coarse_bin &&
          (key > threshold || (key == threshold && pos <= cutoff))) {
        ++selected;
      }
    }
    thread_counts[tid] = selected;
  }
  __syncthreads();
  if (tid < kThreads) {
    owner_counts[tid] = thread_counts[tid] + thread_counts[tid + kThreads];
  }
  __syncthreads();
  if (staged) {
    for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
      const uint32_t key = cand_keys[i];
      const int64_t pos = cand_pos[i];
      if (key > threshold || (key == threshold && pos <= cutoff)) {
        atomicAdd(&owner_counts[pos % kThreads], 1U);
      }
    }
    __syncthreads();
  }

  const uint32_t lane = static_cast<uint32_t>(tid) & 31U;
  uint32_t owned = 0;
  uint32_t inclusive = 0;
  if (tid < kThreads) {
    owned = owner_counts[tid];
    inclusive = warp_inclusive_sum(lane, owned);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid >= kThreads) {
    return;
  }
  uint32_t before = 0;
  for (int warp = 0; warp < (tid >> 5); ++warp) {
    before += warp_sums[warp];
  }
  int64_t slot = static_cast<int64_t>(before + inclusive - owned);
  for (int64_t pos = tid; pos < row_len; pos += kThreads) {
    const uint32_t key =
        score_key(score_bits(row_logits[pos * logits_stride1]));
    if (key > threshold || (key == threshold && pos <= cutoff)) {
      if (slot < topk) {
        topk_indices[row * topk_stride0 + slot * topk_stride1] =
            static_cast<OutT>(pos);
      }
      ++slot;
    }
  }
}

}  // namespace moore_sparse_indexer_topk_detail
}  // namespace infini::ops
#endif
