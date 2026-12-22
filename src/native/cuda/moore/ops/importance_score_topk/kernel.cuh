#ifndef INFINI_OPS_MOORE_IMPORTANCE_SCORE_TOPK_KERNEL_CUH_
#define INFINI_OPS_MOORE_IMPORTANCE_SCORE_TOPK_KERNEL_CUH_
#include <mma.h>
#include <musa_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
namespace infini::ops {
__device__ __forceinline__ float FLAExp(float x) {
  // Triton tl.exp lowers through exp2(x * log2(e)); follow that path for
  // boundary scores so the Top-K ordering matches the reference arithmetic.
  return exp2f(x * 1.4426950408889634f);
}
template <typename Backend, int RowsPerCTA>
__global__ void ImportanceScoreTopkKernel(
    const __mt_bfloat16* __restrict__ q, const __mt_bfloat16* __restrict__ kcmp,
    const float* __restrict__ lse, uint8_t* __restrict__ packed, size_t batch,
    size_t seq_len, size_t heads, size_t dim, size_t groups,
    size_t candidate_len, size_t slots, size_t block_size, float scale,
    size_t lse_layout, bool save_scores, ptrdiff_t qs0, ptrdiff_t qs1,
    ptrdiff_t qs2, ptrdiff_t qs3, ptrdiff_t ks0, ptrdiff_t ks1, ptrdiff_t ks2,
    ptrdiff_t ks3, ptrdiff_t ls0, ptrdiff_t ls1, ptrdiff_t ls2) {
  __shared__ float values[128];
  __shared__ int32_t ids[128];
  __shared__ float original_values[128];
  __shared__ int32_t original_ids[128];
  __shared__ int tie_fallback;
  // These buffers have disjoint lifetimes: scalar scoring uses head_contrib,
  // while WMMA scoring uses q_matrix and dot_matrix. Overlay the scalar
  // scratch with the matrix pair to reduce per-CTA shared-memory residency.
  __shared__ union {
    float head_contrib[128][16];
    struct {
      __mt_bfloat16 q_matrix[16 * 128];
      float dot_matrix[16 * 128];
    } wmma;
  } score_scratch;
  // Candidate-key staging is sized by the dispatched candidate tile. Keeping
  // a fixed 128x128 allocation costs 32 KiB even for the common 4/16/32-key
  // cases and can reduce resident CTAs without improving their WMMA work.
  extern __shared__ __mt_bfloat16 k_matrix[];
  for (int row_iter = 0; row_iter < RowsPerCTA; ++row_iter) {
    const size_t row = static_cast<size_t>(blockIdx.x) * RowsPerCTA + row_iter;
    if (row >= batch * seq_len * groups) continue;
    const size_t g = row % groups, m = (row / groups) % seq_len,
                 b = row / (groups * seq_len);
    const size_t current = m / block_size;
    const size_t active_candidates =
        current + 1 < candidate_len ? current + 1 : candidate_len;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t score_count = batch * seq_len * groups * candidate_len;
    float* scores = reinterpret_cast<float*>(packed);
    int32_t* indices = reinterpret_cast<int32_t*>(
        packed + (save_scores ? score_count * sizeof(float) : 0));
    if (tid < 128) {
      values[tid] = 0.0f;
      ids[tid] = 0;
    }
    __syncthreads();

    const size_t heads_per_group = heads / groups;
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 220
    // A 16-row WMMA tile wastes most of its work for the common GQA layout
    // (one or two query heads per KV group). Use the scalar warp reduction for
    // those groups and reserve WMMA for shapes that fill a meaningful part of
    // the head tile.
    const bool use_wmma = (dim == 128 && heads_per_group >= 8 &&
                           heads_per_group <= 16 && candidate_len <= 128);
    if (use_wmma) {
      const size_t k_tile = candidate_len <= 16   ? 16
                            : candidate_len <= 32 ? 32
                            : candidate_len <= 64 ? 64
                                                  : 128;
      for (int idx = tid; idx < 16 * 128; idx += blockDim.x) {
        const int r = idx / 128, d = idx % 128;
        if (r < static_cast<int>(heads_per_group)) {
          const size_t h = g * heads_per_group + static_cast<size_t>(r);
          const ptrdiff_t qb = static_cast<ptrdiff_t>(b) * qs0 +
                               static_cast<ptrdiff_t>(m) * qs1 +
                               static_cast<ptrdiff_t>(h) * qs2 +
                               static_cast<ptrdiff_t>(d) * qs3;
          const float qv = __bfloat162float(q[qb]);
          score_scratch.wmma.q_matrix[idx] = __float2bfloat16_rn(qv * scale);
        } else
          score_scratch.wmma.q_matrix[idx] = __float2bfloat16_rn(0.0f);
      }
      for (int idx = tid; idx < static_cast<int>(128 * k_tile);
           idx += blockDim.x) {
        const int j = idx / 128, d = idx % 128;
        if (j < static_cast<int>(candidate_len) &&
            j <= static_cast<int>(current) && j != static_cast<int>(current)) {
          const ptrdiff_t kb = static_cast<ptrdiff_t>(b) * ks0 +
                               static_cast<ptrdiff_t>(j) * ks1 +
                               static_cast<ptrdiff_t>(g) * ks2 +
                               static_cast<ptrdiff_t>(d) * ks3;
          k_matrix[idx] = kcmp[kb];
        } else
          k_matrix[idx] = __float2bfloat16_rn(0.0f);
      }
      __syncthreads();
      const int warp_id = tid >> 5;
      const int tile_count = static_cast<int>((active_candidates + 15) / 16);
      const int warp_count = blockDim.x >> 5;
      for (int tile = warp_id; tile < tile_count; tile += warp_count) {
        namespace wmma = mtmusa::wmma;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __mt_bfloat16,
                       wmma::row_major>
            a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __mt_bfloat16,
                       wmma::col_major>
            b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          wmma::load_matrix_sync(a_frag, score_scratch.wmma.q_matrix + kk * 16,
                                 128);
          wmma::load_matrix_sync(b_frag, k_matrix + tile * 16 * 128 + kk * 16,
                                 128);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag, false);
        }
        wmma::store_matrix_sync(score_scratch.wmma.dot_matrix + tile * 16,
                                c_frag, 128, wmma::mem_row_major);
      }
      __syncthreads();
      const int lane = tid & 31;
      const int warp_reduce = tid >> 5;
      const int reduction_warps = blockDim.x >> 5;
      for (size_t base = 0; base < active_candidates; base += 32) {
        for (int wr = warp_reduce; wr < 16; wr += reduction_warps) {
          const size_t j = base + static_cast<size_t>(wr * 2 + lane / 16);
          const size_t r = static_cast<size_t>(lane & 15);
          float part = 0.0f;
          if (j < active_candidates) {
            if (j == current)
              part = 1.0f;
            else if (j < current) {
              const size_t h = g * heads_per_group + r;
              const ptrdiff_t li = lse_layout == 0
                                       ? static_cast<ptrdiff_t>(b) * ls0 +
                                             static_cast<ptrdiff_t>(m) * ls1 +
                                             static_cast<ptrdiff_t>(h) * ls2
                                       : static_cast<ptrdiff_t>(b) * ls0 +
                                             static_cast<ptrdiff_t>(h) * ls1 +
                                             static_cast<ptrdiff_t>(m) * ls2;
              part =
                  FLAExp(score_scratch.wmma.dot_matrix[r * 128 + j] - lse[li]);
            }
          }
          // Match Triton's tl.sum reduction order used by FLA: high-to-low
          // butterfly offsets, with independent 16-lane head groups per warp.
          for (int off = 8; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffff, part, off, 16);
          if ((lane & 15) == 0 && j < active_candidates) {
            values[j] = part;
            // FLA encodes candidates beyond the current block with index 0.
            ids[j] = j <= current ? static_cast<int32_t>(j + 1) : 0;
            if (save_scores) scores[row * candidate_len + j] = part;
          }
        }
      }
    } else
#endif
    {
      // Fallback for dimensions or candidate spans not covered by the matrix
      // tile.
      const int warp_count = blockDim.x >> 5;
      if (dim == 128 && heads_per_group == 2) {
        // Two 16-lane groups in one warp cover adjacent candidate blocks. Each
        // group keeps the dimension reduction wide and accumulates both
        // GQA-head contributions directly, avoiding shared head_contrib
        // staging.
        const size_t candidate_pairs = (active_candidates + 1) / 2;
        for (size_t pair = static_cast<size_t>(warp); pair < candidate_pairs;
             pair += warp_count) {
          const size_t j = pair * 2 + static_cast<size_t>(lane >> 4);
          const int dim_lane = lane & 15;
          float score = 0.0f;
          if (j < active_candidates) {
            if (j == current) {
              // FLA contributes one for the current block from each GQA head.
              score = static_cast<float>(heads_per_group);
            } else if (j < current) {
              for (size_t head_in_group = 0; head_in_group < heads_per_group;
                   ++head_in_group) {
                const size_t h = g * heads_per_group + head_in_group;
                const ptrdiff_t qb = static_cast<ptrdiff_t>(b) * qs0 +
                                     static_cast<ptrdiff_t>(m) * qs1 +
                                     static_cast<ptrdiff_t>(h) * qs2;
                const ptrdiff_t kb = static_cast<ptrdiff_t>(b) * ks0 +
                                     static_cast<ptrdiff_t>(j) * ks1 +
                                     static_cast<ptrdiff_t>(g) * ks2;
                float dot = 0.0f;
                for (size_t d = static_cast<size_t>(dim_lane); d < dim;
                     d += 16) {
                  const float qv =
                      __bfloat162float(q[qb + static_cast<ptrdiff_t>(d) * qs3]);
                  const float kv = __bfloat162float(
                      kcmp[kb + static_cast<ptrdiff_t>(d) * ks3]);
                  const float qscaled =
                      __bfloat162float(__float2bfloat16_rn(qv * scale));
                  dot += qscaled * kv;
                }
                for (int off = 8; off > 0; off >>= 1)
                  dot += __shfl_down_sync(0xffffffff, dot, off, 16);
                if (dim_lane == 0) {
                  const ptrdiff_t li =
                      lse_layout == 0 ? static_cast<ptrdiff_t>(b) * ls0 +
                                            static_cast<ptrdiff_t>(m) * ls1 +
                                            static_cast<ptrdiff_t>(h) * ls2
                                      : static_cast<ptrdiff_t>(b) * ls0 +
                                            static_cast<ptrdiff_t>(h) * ls1 +
                                            static_cast<ptrdiff_t>(m) * ls2;
                  score += FLAExp(dot - lse[li]);
                }
              }
            }
          }
          if (dim_lane == 0 && j < active_candidates) {
            values[j] = score;
            ids[j] = j <= current ? static_cast<int32_t>(j + 1) : 0;
            if (save_scores) scores[row * candidate_len + j] = score;
          }
        }
      } else {
        if (dim == 128 && heads_per_group <= 4) {
          // Two 16-lane subwarps score adjacent candidate blocks for the same
          // head. This halves the number of serial candidate/head tasks per CTA
          // while keeping K loads contiguous within each subwarp.
          const size_t candidate_pairs = (active_candidates + 1) / 2;
          const size_t pair_tasks = candidate_pairs * heads_per_group;
          for (size_t task = static_cast<size_t>(warp); task < pair_tasks;
               task += warp_count) {
            const size_t pair = task / heads_per_group;
            const size_t head_in_group = task % heads_per_group;
            const size_t j = pair * 2 + static_cast<size_t>(lane >> 4);
            if (j < active_candidates) {
              if (j > current)
                score_scratch.head_contrib[j][head_in_group] = 0.0f;
              else if (j == current)
                score_scratch.head_contrib[j][head_in_group] = 1.0f;
              else {
                const size_t h = g * heads_per_group + head_in_group;
                const ptrdiff_t qb = static_cast<ptrdiff_t>(b) * qs0 +
                                     static_cast<ptrdiff_t>(m) * qs1 +
                                     static_cast<ptrdiff_t>(h) * qs2;
                const ptrdiff_t kb = static_cast<ptrdiff_t>(b) * ks0 +
                                     static_cast<ptrdiff_t>(j) * ks1 +
                                     static_cast<ptrdiff_t>(g) * ks2;
                float dot = 0.0f;
                for (size_t d = static_cast<size_t>(lane & 15); d < dim;
                     d += 16) {
                  const float qv =
                      __bfloat162float(q[qb + static_cast<ptrdiff_t>(d) * qs3]);
                  const float kv = __bfloat162float(
                      kcmp[kb + static_cast<ptrdiff_t>(d) * ks3]);
                  const float qscaled =
                      __bfloat162float(__float2bfloat16_rn(qv * scale));
                  dot += qscaled * kv;
                }
                for (int off = 8; off > 0; off >>= 1)
                  dot += __shfl_down_sync(0xffffffff, dot, off, 16);
                if ((lane & 15) == 0) {
                  ptrdiff_t li = lse_layout == 0
                                     ? static_cast<ptrdiff_t>(b) * ls0 +
                                           static_cast<ptrdiff_t>(m) * ls1 +
                                           static_cast<ptrdiff_t>(h) * ls2
                                     : static_cast<ptrdiff_t>(b) * ls0 +
                                           static_cast<ptrdiff_t>(h) * ls1 +
                                           static_cast<ptrdiff_t>(m) * ls2;
                  score_scratch.head_contrib[j][head_in_group] =
                      FLAExp(dot - lse[li]);
                }
              }
            }
          }
        } else {
          for (size_t task = static_cast<size_t>(warp);
               task < active_candidates * heads_per_group; task += warp_count) {
            const size_t j = task / heads_per_group;
            const size_t head_in_group = task % heads_per_group;
            if (j > current) {
              score_scratch.head_contrib[j][head_in_group] = 0.0f;
            } else if (j == current) {
              score_scratch.head_contrib[j][head_in_group] = 1.0f;
            } else {
              const size_t h = g * heads_per_group + head_in_group;
              const ptrdiff_t qb = static_cast<ptrdiff_t>(b) * qs0 +
                                   static_cast<ptrdiff_t>(m) * qs1 +
                                   static_cast<ptrdiff_t>(h) * qs2;
              const ptrdiff_t kb = static_cast<ptrdiff_t>(b) * ks0 +
                                   static_cast<ptrdiff_t>(j) * ks1 +
                                   static_cast<ptrdiff_t>(g) * ks2;
              float dot = 0.0f;
              for (size_t d = lane; d < dim; d += 32) {
                const float qv =
                    __bfloat162float(q[qb + static_cast<ptrdiff_t>(d) * qs3]);
                const float kv = __bfloat162float(
                    kcmp[kb + static_cast<ptrdiff_t>(d) * ks3]);
                const float qscaled =
                    __bfloat162float(__float2bfloat16_rn(qv * scale));
                dot += qscaled * kv;
              }
              for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, off, 32);
              if (lane == 0) {
                ptrdiff_t li = lse_layout == 0
                                   ? static_cast<ptrdiff_t>(b) * ls0 +
                                         static_cast<ptrdiff_t>(m) * ls1 +
                                         static_cast<ptrdiff_t>(h) * ls2
                                   : static_cast<ptrdiff_t>(b) * ls0 +
                                         static_cast<ptrdiff_t>(h) * ls1 +
                                         static_cast<ptrdiff_t>(m) * ls2;
                score_scratch.head_contrib[j][head_in_group] =
                    FLAExp(dot - lse[li]);
              }
            }
          }
        }
        __syncthreads();
        for (size_t j = static_cast<size_t>(warp); j < active_candidates;
             j += warp_count) {
          float part = lane < 16 ? score_scratch.head_contrib[j][lane] : 0.0f;
          for (int off = 8; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffff, part, off, 16);
          if (lane == 0) {
            values[j] = part;
            // Keep the FLA sentinel for future (not-yet-selectable) blocks.
            ids[j] = j <= current ? static_cast<int32_t>(j + 1) : 0;
            if (save_scores) scores[row * candidate_len + j] = part;
          }
        }
      }
    }
    if (save_scores) {
      for (size_t j = active_candidates + static_cast<size_t>(tid);
           j < candidate_len; j += blockDim.x)
        scores[row * candidate_len + j] = 0.0f;
    }
    __syncthreads();

    // Save the exact legacy inputs. For sparse rows with enough candidates,
    // sort only the next power-of-two candidate span. If a tie touches the
    // selected boundary, replay the legacy 64-wide network to preserve its
    // exact tie ordering.
    if (tid < 128) {
      if (candidate_len > 64 && static_cast<size_t>(tid) >= candidate_len)
        values[tid] = -INFINITY;
      original_values[tid] = values[tid];
      original_ids[tid] = ids[tid];
    }
    __syncthreads();

    // Use a CTA-wide pairwise bitonic network for 65-128 candidates. The
    // smaller V12 shapes keep the warp-shuffle network and its exact legacy tie
    // fallback.
    if (candidate_len > 64) {
      for (int width = 2; width <= 128; width <<= 1) {
        for (int offset = width >> 1; offset > 0; offset >>= 1) {
          if (tid < 128) {
            const int partner = tid ^ offset;
            if (partner > tid) {
              const float a = values[tid], b = values[partner];
              const int32_t ia = ids[tid], ib = ids[partner];
              // Sort by score descending, then block id ascending. The explicit
              // secondary key makes near-tie ordering deterministic and keeps
              // every candidate exactly once through the network.
              const bool descending = (tid & width) == 0;
              const bool swap = descending ? (a < b || (a == b && ia > ib))
                                           : (a > b || (a == b && ia < ib));
              if (swap) {
                values[tid] = b;
                ids[tid] = ib;
                values[partner] = a;
                ids[partner] = ia;
              }
            }
          }
          __syncthreads();
        }
      }
      if (tid < slots) indices[row * slots + tid] = ids[tid] - 1;
      continue;
    }

    int sort_n = 1, sort_levels = 0;
    while (sort_n < static_cast<int>(candidate_len) && sort_n < 64) {
      sort_n <<= 1;
      ++sort_levels;
    }
    const bool compact = (candidate_len <= 32 && sort_n <= 32);
    if (compact) {
      if (warp == 0) {
        float sort_value = tid < sort_n ? values[tid] : -INFINITY;
        int32_t sort_id = tid < sort_n ? ids[tid] : 0;
        for (int stage = 1; stage <= sort_levels; ++stage) {
          for (int round = 0; round < stage; ++round) {
            const int offset = 1 << (stage - round - 1);
            const float other_value =
                __shfl_xor_sync(0xffffffff, sort_value, offset, 32);
            const int32_t other_id =
                __shfl_xor_sync(0xffffffff, sort_id, offset, 32);
            const bool left = (tid & offset) == 0;
            const bool descending =
                (stage == sort_levels) ? true : (((tid >> stage) & 1) != 0);
            const bool swap = (sort_value > other_value) != descending;
            const bool take_other = left ? swap : !swap;
            if (tid < sort_n && take_other) {
              sort_value = other_value;
              sort_id = other_id;
            }
          }
        }
        const int upto = static_cast<int>(slots) < sort_n - 1
                             ? static_cast<int>(slots)
                             : sort_n - 1;
        const float next_value =
            __shfl_down_sync(0xffffffff, sort_value, 1, 32);
        const int32_t next_id = __shfl_down_sync(0xffffffff, sort_id, 1, 32);
        // Replaying the legacy network is only needed when equal scores carry
        // distinct block IDs. Repeated sentinel IDs beyond the active prefix do
        // not affect the returned order and should not disable the compact
        // sort.
        const unsigned tie_mask =
            __ballot_sync(0xffffffff, tid < upto && sort_value == next_value &&
                                          sort_id != next_id);
        if (tid == 0) tie_fallback = tie_mask ? 1 : 0;
        if (tid < sort_n) {
          values[tid] = sort_value;
          ids[tid] = sort_id;
        }
      }
      __syncthreads();
    } else {
      tie_fallback = 1;
      __syncthreads();
    }

    if (!compact || tie_fallback) {
      if (tid < 64) {
        values[tid] = original_values[tid];
        ids[tid] = original_ids[tid];
      }
      __syncthreads();
      if (warp == 0) {
        float v0 = values[tid], v1 = values[tid + 32];
        int32_t i0 = ids[tid], i1 = ids[tid + 32];
        for (int stage = 1; stage <= 6; ++stage) {
          const bool final_desc = (stage == 6);
          for (int round = 0; round < stage; ++round) {
            const int offset = 1 << (stage - round - 1);
            if (offset == 32) {
              const bool descending =
                  final_desc ? true : (((tid >> stage) & 1) != 0);
              const bool swap = (v0 > v1) != descending;
              if (swap) {
                const float tv = v0;
                v0 = v1;
                v1 = tv;
                const int32_t ti = i0;
                i0 = i1;
                i1 = ti;
              }
            } else {
              const float p0 = __shfl_xor_sync(0xffffffff, v0, offset, 32);
              const float p1 = __shfl_xor_sync(0xffffffff, v1, offset, 32);
              const int32_t q0 = __shfl_xor_sync(0xffffffff, i0, offset, 32);
              const int32_t q1 = __shfl_xor_sync(0xffffffff, i1, offset, 32);
              const bool left0 = (tid & offset) == 0;
              const bool left1 = ((tid + 32) & offset) == 0;
              const bool desc0 =
                  final_desc ? true : (((tid >> stage) & 1) != 0);
              const bool desc1 =
                  final_desc ? true : ((((tid + 32) >> stage) & 1) != 0);
              const bool swap0 = (left0 ? (v0 > p0) : (p0 > v0)) != desc0;
              const bool swap1 = (left1 ? (v1 > p1) : (p1 > v1)) != desc1;
              if (swap0) {
                v0 = p0;
                i0 = q0;
              }
              if (swap1) {
                v1 = p1;
                i1 = q1;
              }
            }
          }
        }
        values[tid] = v0;
        values[tid + 32] = v1;
        ids[tid] = i0;
        ids[tid + 32] = i1;
      }
      __syncthreads();
    }
    if (tid < slots) indices[row * slots + tid] = ids[tid] - 1;
  }
}

}  // namespace infini::ops
#endif
