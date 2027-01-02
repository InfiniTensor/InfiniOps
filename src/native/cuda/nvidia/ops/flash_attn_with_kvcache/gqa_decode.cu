#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "native/cuda/nvidia/ops/flash_attn_with_kvcache/gqa_decode.h"

namespace infini::ops {
namespace {

constexpr float kLog2e = 1.4426950408889634074f;
constexpr int kTileTokens = 128;

constexpr std::size_t AlignUp256(std::size_t n) {
  return (n + 255u) & ~static_cast<std::size_t>(255u);
}

__device__ __forceinline__ uint4 LdGlobalCsU4(const uint4* ptr) {
  uint4 ret;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
               : "l"(ptr));
  return ret;
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half FromFloat<__half>(float v) {
  return __float2half_rn(v);
}

template <typename T>
__device__ __forceinline__ void MmaM16N8K16(float& d0, float& d1, float& d2,
                                            float& d3, uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ uint32_t PackU16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Stage 1: Ampere Tensor Core (mma.m16n8k16) Split-K Tile-128 GQA
// FlashDecoding.
// - Handles kQTile (2 or 8) Q heads per KV head in one CTA, sharing a single
//   coalesced uint4 streaming HBM read of K and V across all Q heads.
// - For active_len <= 512, keeps all tiles in a single split with exact
//   Tile-128 base-2 softmax, BF16/FP16 P-quantization, and
//   MemoryEfficientAttentionNormalize epilogue matching PyTorch fmha_cutlassF
//   bit-for-bit on sm_80+.
// - For active_len > 512, splits in 32-token blocks across num_splits to
//   saturate all SMs on long contexts (e.g., 1024/2048+ decode).
// Block: dim3(32, 4) (128 threads), Grid: (num_splits, num_kv_heads * q_tiles,
// B).
template <typename T, int kHeadDim, int kQTile>
__global__ void GqaDecodeMmaStage1Kernel(
    const T* __restrict__ q_ptr, const T* __restrict__ k_cache,
    const T* __restrict__ v_cache, const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ block_table, float* __restrict__ partial_o,
    float* __restrict__ partial_lse, int num_q_heads, int num_kv_heads,
    int q_tiles_per_kv, int num_splits, int block_size, int max_blocks_per_seq,
    int window_left, float scale, int64_t q_batch_stride, int64_t q_head_stride,
    int64_t k_block_stride, int64_t k_slot_stride, int64_t k_head_stride,
    int64_t v_block_stride, int64_t v_slot_stride, int64_t v_head_stride) {
  constexpr int kWarps = 4;
  constexpr int kThreads = 32 * kWarps;  // 128
  constexpr int kPadStride =
      kHeadDim + 8;  // 16-byte aligned, avoids bank conflicts
  constexpr int kVec4PerRow = kHeadDim / 8;  // 8, 16, 32, or 64 uint4s per row
  constexpr int kDStrips =
      kHeadDim / (8 * kWarps);  // 2, 4, 8, or 16 strips/warp

  const int split_idx = blockIdx.x;
  const int combined = blockIdx.y;
  const int batch_idx = blockIdx.z;
  const int kv_head = combined / q_tiles_per_kv;
  const int q_tile = combined % q_tiles_per_kv;
  const int group_size = num_q_heads / num_kv_heads;
  const int q_head_base = kv_head * group_size + q_tile * kQTile;
  const int valid_q = min(kQTile, (kv_head + 1) * group_size - q_head_base);

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid_linear = warp * 32 + lane;
  const int gid = lane >> 2;  // 0..7
  const int tid = lane & 3;   // 0..3

  const int seqlen = cache_seqlens[batch_idx];
  const int win_start = (window_left >= 0 && seqlen > window_left + 1)
                            ? (seqlen - (window_left + 1))
                            : 0;
  const int active_len = max(0, seqlen - win_start);

  int tok_start = 0;
  int tok_end = 0;
  if (active_len <= 512) {
    if (split_idx > 0 || active_len == 0) {
      if (warp == 0 && lane < valid_q) {
        const int qh = q_head_base + lane;
        partial_lse[(static_cast<int64_t>(batch_idx) * num_q_heads + qh) *
                        num_splits +
                    split_idx] = -INFINITY;
      }
      return;
    }
    tok_start = 0;
    tok_end = active_len;
  } else {
    const int blocks32 = (active_len + 31) / 32;
    const int b_start = (split_idx * blocks32) / num_splits;
    const int b_end = ((split_idx + 1) * blocks32) / num_splits;
    tok_start = b_start * 32;
    tok_end = min(active_len, b_end * 32);
    if (tok_start >= tok_end) {
      if (warp == 0 && lane < valid_q) {
        const int qh = q_head_base + lane;
        partial_lse[(static_cast<int64_t>(batch_idx) * num_q_heads + qh) *
                        num_splits +
                    split_idx] = -INFINITY;
      }
      return;
    }
  }

  // Static shared memory budget (worst case kHeadDim=512, kQTile=8):
  // s_kv: 32 * 520 * 2 = 33,280 B
  // s_q:   8 * 512 * 2 =  8,192 B
  // s_scores: 8 * 128 * 4 = 4,096 B
  // s_p:      8 * 128 * 2 = 2,048 B
  // scalars:  96 B -> Total = 47,712 B < 49,152 B (48 KB).
  // For sliding layers (kHeadDim=256, kQTile=2): Total = 19,480 B.
  __shared__ alignas(16) uint16_t s_kv[32][kPadStride];
  __shared__ alignas(16) uint16_t s_q[kQTile][kHeadDim];
  __shared__ float s_scores[kQTile][kTileTokens];
  __shared__ alignas(16) uint16_t s_p[kQTile][kTileTokens];
  __shared__ float s_m[kQTile];
  __shared__ float s_l[kQTile];
  __shared__ float s_alpha[kQTile];

  // Cooperatively load Q[0..valid_q-1, 0..kHeadDim-1] into smem via uint4.
  for (int idx = tid_linear; idx < valid_q * kVec4PerRow; idx += kThreads) {
    const int qi = idx / kVec4PerRow;
    const int c = idx % kVec4PerRow;
    const T* qp =
        q_ptr + batch_idx * q_batch_stride + (q_head_base + qi) * q_head_stride;
    reinterpret_cast<uint4*>(s_q[qi])[c] =
        reinterpret_cast<const uint4*>(qp)[c];
  }
  if (warp == 0 && lane < kQTile) {
    s_m[lane] = -INFINITY;
    s_l[lane] = 0.0f;
    s_alpha[lane] = 1.0f;
  }
  __syncthreads();

  float o_reg[kDStrips][2];
#pragma unroll
  for (int s = 0; s < kDStrips; ++s) {
    o_reg[s][0] = 0.0f;
    o_reg[s][1] = 0.0f;
  }

  const float score_scale = scale * kLog2e;
  const int32_t* bt_row =
      block_table ? (block_table + batch_idx * max_blocks_per_seq) : nullptr;
  const T* k_head_base = k_cache + kv_head * k_head_stride;
  const T* v_head_base = v_cache + kv_head * v_head_stride;

  const int split_len = tok_end - tok_start;
  const int num_tiles = (split_len + kTileTokens - 1) / kTileTokens;
  const bool q_valid = (gid < valid_q);

  for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
    const int base_pos = win_start + tok_start + tile_idx * kTileTokens;
    const int tile_len = min(kTileTokens, win_start + tok_end - base_pos);

    // Pass 1: Stage 32 K tokens at a time via coalesced streaming uint4 loads,
    // then 4 warps each compute 8 K tokens via mma.m16n8k16 sequentially over
    // k0.
    for (int t_chunk = 0; t_chunk < tile_len; t_chunk += 32) {
      const int chunk_rows = min(32, tile_len - t_chunk);
      for (int idx = tid_linear; idx < chunk_rows * kVec4PerRow;
           idx += kThreads) {
        const int r = idx / kVec4PerRow;
        const int c = idx % kVec4PerRow;
        const int pos = base_pos + t_chunk + r;
        int phys_block = batch_idx;
        int slot = pos;
        if (bt_row != nullptr) {
          const int lb = pos / block_size;
          slot = pos - lb * block_size;
          phys_block = bt_row[lb];
        }
        const T* kp =
            k_head_base + phys_block * k_block_stride + slot * k_slot_stride;
        reinterpret_cast<uint4*>(s_kv[r])[c] =
            LdGlobalCsU4(reinterpret_cast<const uint4*>(kp) + c);
      }
      __syncthreads();

      const int t_local_base = warp * 8;
      if (t_local_base < chunk_rows) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const bool k_valid = (t_local_base + gid < chunk_rows);
        const uint16_t* q_row = q_valid ? s_q[gid] : nullptr;
        const uint16_t* k_row = k_valid ? s_kv[t_local_base + gid] : nullptr;
        for (int k0 = 0; k0 < kHeadDim; k0 += 16) {
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b1 = 0u;
          if (q_valid) {
            a0 = *reinterpret_cast<const uint32_t*>(q_row + k0 + 2 * tid);
            a2 = *reinterpret_cast<const uint32_t*>(q_row + k0 + 8 + 2 * tid);
          }
          if (k_valid) {
            b0 = *reinterpret_cast<const uint32_t*>(k_row + k0 + 2 * tid);
            b1 = *reinterpret_cast<const uint32_t*>(k_row + k0 + 8 + 2 * tid);
          }
          MmaM16N8K16<T>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
        if (q_valid) {
          const int t0 = t_chunk + t_local_base + 2 * tid;
          if (t0 < tile_len) s_scores[gid][t0] = d0 * score_scale;
          if (t0 + 1 < tile_len) s_scores[gid][t0 + 1] = d1 * score_scale;
        }
      }
      __syncthreads();
    }

    // Tile-128 base-2 softmax: 1 warp per Q head.
    // Match fmha_cutlassF's 4-chunk x 32-key quad reduction order so FP32
    // normalization sum matches bit-for-bit.
    for (int qi = warp; qi < valid_q; qi += kWarps) {
      float local_max = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = lane + j * 32;
        if (idx < tile_len) {
          local_max = fmaxf(local_max, s_scores[qi][idx]);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_max =
            fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
      }
      const float m_prev = s_m[qi];
      const float m_new = fmaxf(m_prev, local_max);
      const float alpha = (m_prev < m_new) ? exp2f(m_prev - m_new) : 1.0f;

      // Lanes 0..15 mirror fmha_cutlassF's 4 warps x 4 quad-lanes over 128
      // keys.
      float chunk_sum = 0.0f;
      if (lane < 16) {
        const int k_base = (lane >> 2) * 32;
        const int q_lane = lane & 3;
#pragma unroll
        for (int n = 0; n < 32; n += 8) {
          const int i0 = k_base + n + 2 * q_lane;
          const int i1 = i0 + 1;
          if (i0 < tile_len) {
            const float p0 = exp2f(s_scores[qi][i0] - m_new);
            chunk_sum += p0;
            T p0_lo = FromFloat<T>(p0);
            uint16_t b0;
            memcpy(&b0, &p0_lo, sizeof(b0));
            s_p[qi][i0] = b0;
          } else {
            s_p[qi][i0] = 0u;
          }
          if (i1 < tile_len) {
            const float p1 = exp2f(s_scores[qi][i1] - m_new);
            chunk_sum += p1;
            T p1_lo = FromFloat<T>(p1);
            uint16_t b1;
            memcpy(&b1, &p1_lo, sizeof(b1));
            s_p[qi][i1] = b1;
          } else {
            s_p[qi][i1] = 0u;
          }
        }
      }
      chunk_sum += __shfl_xor_sync(0xffffffff, chunk_sum, 1);
      chunk_sum += __shfl_xor_sync(0xffffffff, chunk_sum, 2);
      const float c0 = __shfl_sync(0xffffffff, chunk_sum, 0);
      const float c1 = __shfl_sync(0xffffffff, chunk_sum, 4);
      const float c2 = __shfl_sync(0xffffffff, chunk_sum, 8);
      const float c3 = __shfl_sync(0xffffffff, chunk_sum, 12);
      if (lane == 0) {
        s_alpha[qi] = alpha;
        // Match fmha_cutlassF: s_prime[id] *= alpha is rounded before adding
        // the 4 warp-chunk sums (prevents FMA contraction of s_l * alpha + c0).
        float total_row = __fmul_rn(s_l[qi], alpha);
        total_row = __fadd_rn(total_row, c0);
        total_row = __fadd_rn(total_row, c1);
        total_row = __fadd_rn(total_row, c2);
        total_row = __fadd_rn(total_row, c3);
        s_l[qi] = total_row;
        s_m[qi] = m_new;
      }
    }
    __syncthreads();

    // Pass 2: Stage 32 V tokens at a time via coalesced streaming uint4 loads
    // (halving __syncthreads() barriers), running 1 or 2 sequential k=16 MMA
    // steps into per-tile t_reg (exact fmha_cutlassF order).
    float t_reg[kDStrips][2];
#pragma unroll
    for (int s = 0; s < kDStrips; ++s) {
      t_reg[s][0] = 0.0f;
      t_reg[s][1] = 0.0f;
    }
    for (int t0 = 0; t0 < tile_len; t0 += 32) {
      const int chunk_rows = min(32, tile_len - t0);
      const int padded_rows = (chunk_rows <= 16) ? 16 : 32;
      for (int idx = tid_linear; idx < chunk_rows * kVec4PerRow;
           idx += kThreads) {
        const int r = idx / kVec4PerRow;
        const int c = idx % kVec4PerRow;
        const int pos = base_pos + t0 + r;
        int phys_block = batch_idx;
        int slot = pos;
        if (bt_row != nullptr) {
          const int lb = pos / block_size;
          slot = pos - lb * block_size;
          phys_block = bt_row[lb];
        }
        const T* vp =
            v_head_base + phys_block * v_block_stride + slot * v_slot_stride;
        reinterpret_cast<uint4*>(s_kv[r])[c] =
            LdGlobalCsU4(reinterpret_cast<const uint4*>(vp) + c);
      }
      if (chunk_rows < padded_rows) {
        for (int idx = tid_linear;
             idx < (padded_rows - chunk_rows) * kVec4PerRow; idx += kThreads) {
          const int r = chunk_rows + idx / kVec4PerRow;
          const int c = idx % kVec4PerRow;
          reinterpret_cast<uint4*>(s_kv[r])[c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      const int n_subs = (chunk_rows <= 16) ? 1 : 2;
      for (int sub = 0; sub < n_subs; ++sub) {
        const int roff = sub * 16;
        uint32_t a0 = 0u, a2 = 0u;
        if (q_valid) {
          a0 = *reinterpret_cast<const uint32_t*>(
              &s_p[gid][t0 + roff + 2 * tid]);
          a2 = *reinterpret_cast<const uint32_t*>(
              &s_p[gid][t0 + roff + 8 + 2 * tid]);
        }
        const int k0 = roff + 2 * tid;
        const int k1 = k0 + 1;
        const int k2 = roff + 8 + 2 * tid;
        const int k3 = k2 + 1;

#pragma unroll
        for (int s = 0; s < kDStrips; ++s) {
          const int d_base = (warp + s * kWarps) * 8;
          const int col = d_base + gid;
          const uint32_t b0 = PackU16(s_kv[k0][col], s_kv[k1][col]);
          const uint32_t b1 = PackU16(s_kv[k2][col], s_kv[k3][col]);
          float d2 = 0.0f, d3 = 0.0f;
          MmaM16N8K16<T>(t_reg[s][0], t_reg[s][1], d2, d3, a0, 0u, a2, 0u, b0,
                         b1);
        }
      }
      if (t0 + 32 < tile_len || tile_idx + 1 < num_tiles) {
        __syncthreads();
      }
    }

    // Epilogue merge matching MemoryEfficientAttentionNormalize:
    // - is_first: o = inv_l * t_reg
    // - middle tile (!is_last): o = fmaf(alpha, o, t_reg)
    // - final tile (is_last):   o = fmaf(inv_l, t_reg, __fmul_rn(beta, o))
    if (q_valid) {
      const bool is_first = (tile_idx == 0);
      const bool is_last = (tile_idx + 1 == num_tiles);
      const float inv_l =
          (is_last && s_l[gid] > 0.0f) ? (1.0f / s_l[gid]) : 1.0f;
      if (is_first) {
#pragma unroll
        for (int s = 0; s < kDStrips; ++s) {
          o_reg[s][0] = inv_l * t_reg[s][0];
          o_reg[s][1] = inv_l * t_reg[s][1];
        }
      } else if (!is_last) {
        const float alpha_prev = s_alpha[gid];
#pragma unroll
        for (int s = 0; s < kDStrips; ++s) {
          o_reg[s][0] = fmaf(alpha_prev, o_reg[s][0], t_reg[s][0]);
          o_reg[s][1] = fmaf(alpha_prev, o_reg[s][1], t_reg[s][1]);
        }
      } else {
        const float beta = __fmul_rn(inv_l, s_alpha[gid]);
#pragma unroll
        for (int s = 0; s < kDStrips; ++s) {
          o_reg[s][0] = fmaf(inv_l, t_reg[s][0], __fmul_rn(beta, o_reg[s][0]));
          o_reg[s][1] = fmaf(inv_l, t_reg[s][1], __fmul_rn(beta, o_reg[s][1]));
        }
      }
    }
  }

  // Write normalized partial_o directly from registers (zero warp reduction).
  if (gid < valid_q) {
    const int qh = q_head_base + gid;
    const int64_t idx =
        (static_cast<int64_t>(batch_idx) * num_q_heads + qh) * num_splits +
        split_idx;
    const float m_all = s_m[gid];
    const float l_all = s_l[gid];
    if (warp == 0 && tid == 0) {
      partial_lse[idx] = (l_all > 0.0f) ? (m_all + log2f(l_all)) : -INFINITY;
    }
    float* dst = partial_o + idx * kHeadDim;
#pragma unroll
    for (int s = 0; s < kDStrips; ++s) {
      const int d_base = (warp + s * kWarps) * 8;
      *reinterpret_cast<float2*>(dst + d_base + 2 * tid) =
          make_float2(o_reg[s][0], o_reg[s][1]);
    }
  }
}

// Stage 2: Combine base-2 LSE split partials -> final BF16/FP16 output.
// Grid: (num_q_heads, B), Block: max(32, kHeadDim / 4) threads.
template <typename T, int kHeadDim>
__global__ void GqaDecodeCombineKernel(const float* __restrict__ partial_o,
                                       const float* __restrict__ partial_lse,
                                       T* __restrict__ out_ptr, int num_q_heads,
                                       int num_splits, int64_t o_batch_stride,
                                       int64_t o_head_stride) {
  const int qh = blockIdx.x;
  const int batch_idx = blockIdx.y;
  const int tid = threadIdx.x;

  const float* lse_row =
      partial_lse +
      (static_cast<int64_t>(batch_idx) * num_q_heads + qh) * num_splits;
  const float* o_base =
      partial_o + (static_cast<int64_t>(batch_idx) * num_q_heads + qh) *
                      num_splits * kHeadDim;

  __shared__ float s_weights[64];
  __shared__ float s_inv_sum;

  if (tid == 0) {
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
      m_max = fmaxf(m_max, lse_row[s]);
    }
    float sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lse = lse_row[s];
      const float w = (lse > -INFINITY) ? exp2f(lse - m_max) : 0.0f;
      s_weights[s] = w;
      sum += w;
    }
    s_inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
  }
  __syncthreads();

  const float inv_sum = s_inv_sum;
  T* dst = out_ptr + batch_idx * o_batch_stride + qh * o_head_stride;
  constexpr int kVec4Count = kHeadDim / 4;
  if (tid < kVec4Count) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float w = s_weights[s];
      if (w != 0.0f) {
        const float4 v =
            reinterpret_cast<const float4*>(o_base + s * kHeadDim)[tid];
        a0 = fmaf(w, v.x, a0);
        a1 = fmaf(w, v.y, a1);
        a2 = fmaf(w, v.z, a2);
        a3 = fmaf(w, v.w, a3);
      }
    }
    dst[tid * 4 + 0] = FromFloat<T>(a0 * inv_sum);
    dst[tid * 4 + 1] = FromFloat<T>(a1 * inv_sum);
    dst[tid * 4 + 2] = FromFloat<T>(a2 * inv_sum);
    dst[tid * 4 + 3] = FromFloat<T>(a3 * inv_sum);
  }
}

template <typename T, int kHeadDim>
void LaunchForShape(const void* q, const void* k_cache, const void* v_cache,
                    const int32_t* seqlens, const int32_t* block_table,
                    float* partial_o, float* partial_lse, void* out, int B,
                    int H_q, int H_kv, int num_splits, int block_size,
                    int max_blocks, int window_left, float scale, int64_t q_bs,
                    int64_t q_hs, int64_t k_bs, int64_t k_ss, int64_t k_hs,
                    int64_t v_bs, int64_t v_ss, int64_t v_hs, int64_t o_bs,
                    int64_t o_hs, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const int group = H_q / H_kv;
  dim3 block(32, kWarps);
  if (group <= 2) {
    constexpr int kQTile = 2;
    const int q_tiles = 1;
    dim3 grid(static_cast<unsigned>(num_splits),
              static_cast<unsigned>(H_kv * q_tiles), static_cast<unsigned>(B));
    GqaDecodeMmaStage1Kernel<T, kHeadDim, kQTile><<<grid, block, 0, stream>>>(
        reinterpret_cast<const T*>(q), reinterpret_cast<const T*>(k_cache),
        reinterpret_cast<const T*>(v_cache), seqlens, block_table, partial_o,
        partial_lse, H_q, H_kv, q_tiles, num_splits, block_size, max_blocks,
        window_left, scale, q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs);
  } else {
    constexpr int kQTile = 8;
    const int q_tiles = (group + kQTile - 1) / kQTile;
    dim3 grid(static_cast<unsigned>(num_splits),
              static_cast<unsigned>(H_kv * q_tiles), static_cast<unsigned>(B));
    GqaDecodeMmaStage1Kernel<T, kHeadDim, kQTile><<<grid, block, 0, stream>>>(
        reinterpret_cast<const T*>(q), reinterpret_cast<const T*>(k_cache),
        reinterpret_cast<const T*>(v_cache), seqlens, block_table, partial_o,
        partial_lse, H_q, H_kv, q_tiles, num_splits, block_size, max_blocks,
        window_left, scale, q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs);
  }
  constexpr unsigned kCombineThreads =
      (kHeadDim / 4) < 32 ? 32 : static_cast<unsigned>(kHeadDim / 4);
  GqaDecodeCombineKernel<T, kHeadDim>
      <<<dim3(static_cast<unsigned>(H_q), static_cast<unsigned>(B)),
         kCombineThreads, 0, stream>>>(partial_o, partial_lse,
                                       reinterpret_cast<T*>(out), H_q,
                                       num_splits, o_bs, o_hs);
}

template <typename T>
void DispatchHeadDim(const void* q, const void* k_cache, const void* v_cache,
                     const int32_t* seqlens, const int32_t* block_table,
                     float* partial_o, float* partial_lse, void* out, int B,
                     int H_q, int H_kv, int head_dim, int num_splits,
                     int block_size, int max_blocks, int window_left,
                     float scale, int64_t q_bs, int64_t q_hs, int64_t k_bs,
                     int64_t k_ss, int64_t k_hs, int64_t v_bs, int64_t v_ss,
                     int64_t v_hs, int64_t o_bs, int64_t o_hs,
                     cudaStream_t stream) {
  if (head_dim == 64) {
    LaunchForShape<T, 64>(
        q, k_cache, v_cache, seqlens, block_table, partial_o, partial_lse, out,
        B, H_q, H_kv, num_splits, block_size, max_blocks, window_left, scale,
        q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs, o_bs, o_hs, stream);
  } else if (head_dim == 128) {
    LaunchForShape<T, 128>(
        q, k_cache, v_cache, seqlens, block_table, partial_o, partial_lse, out,
        B, H_q, H_kv, num_splits, block_size, max_blocks, window_left, scale,
        q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs, o_bs, o_hs, stream);
  } else if (head_dim == 256) {
    LaunchForShape<T, 256>(
        q, k_cache, v_cache, seqlens, block_table, partial_o, partial_lse, out,
        B, H_q, H_kv, num_splits, block_size, max_blocks, window_left, scale,
        q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs, o_bs, o_hs, stream);
  } else if (head_dim == 512) {
    LaunchForShape<T, 512>(
        q, k_cache, v_cache, seqlens, block_table, partial_o, partial_lse, out,
        B, H_q, H_kv, num_splits, block_size, max_blocks, window_left, scale,
        q_bs, q_hs, k_bs, k_ss, k_hs, v_bs, v_ss, v_hs, o_bs, o_hs, stream);
  } else {
    std::fprintf(stderr,
                 "%s:%d (%s): Unsupported NVIDIA GQA decode `head_dim`.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "Unsupported NVIDIA GQA decode `head_dim`");
    std::abort();
  }
}

}  // namespace

struct Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 2>::Impl {
  int batch_size = 0;
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int block_size = 0;
  int max_blocks_per_seq = 0;
  int window_left = -1;
  int num_splits = 1;
  float scale = 1.0f;
  std::optional<double> requested_scale;
  std::array<int64_t, 2> requested_window{-1, -1};
  int64_t requested_splits = 0;
  int64_t q_batch_stride = 0;
  int64_t q_head_stride = 0;
  int64_t k_block_stride = 0;
  int64_t k_slot_stride = 0;
  int64_t k_head_stride = 0;
  int64_t v_block_stride = 0;
  int64_t v_slot_stride = 0;
  int64_t v_head_stride = 0;
  int64_t o_batch_stride = 0;
  int64_t o_head_stride = 0;
  std::size_t partial_o_bytes = 0;
  std::size_t workspace_bytes = 0;
};

void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 2>::prepare(
    const Tensor& q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor>& /*lengths*/,
    const std::optional<Tensor>& blocks, const std::optional<double>& scale,
    const std::vector<int64_t>& window_size, int64_t splits, Tensor out,
    int64_t /*logical_bound*/) {
  auto state = std::make_shared<Impl>();
  state->batch_size = static_cast<int>(q.size(0));
  state->num_q_heads = static_cast<int>(q.size(2));
  state->num_kv_heads = static_cast<int>(k_cache.size(2));
  state->head_dim = static_cast<int>(q.size(3));
  state->block_size = static_cast<int>(k_cache.size(1));
  state->max_blocks_per_seq = blocks ? static_cast<int>(blocks->size(1)) : 0;
  state->window_left = static_cast<int>(window_size[0]);
  state->requested_scale = scale;
  state->requested_window = {window_size[0], window_size[1]};
  state->requested_splits = splits;
  state->scale = static_cast<float>(
      scale.value_or(1.0 / std::sqrt(static_cast<double>(state->head_dim))));
  if (!std::isfinite(state->scale)) {
    std::fprintf(stderr, "%s:%d (%s): Nonfinite NVIDIA GQA decode scale.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "Nonfinite NVIDIA GQA decode scale");
    std::abort();
  }
  state->q_batch_stride = q.stride(0);
  state->q_head_stride = q.stride(2);
  state->k_block_stride = k_cache.stride(0);
  state->k_slot_stride = k_cache.stride(1);
  state->k_head_stride = k_cache.stride(2);
  state->v_block_stride = v_cache.stride(0);
  state->v_slot_stride = v_cache.stride(1);
  state->v_head_stride = v_cache.stride(2);
  state->o_batch_stride = out.stride(0);
  state->o_head_stride = out.stride(2);

  if (splits > 0) {
    state->num_splits = static_cast<int>(std::min<int64_t>(splits, 64));
  } else {
    const int group = state->num_q_heads / state->num_kv_heads;
    const int q_tiles = (group <= 2) ? 1 : ((group + 7) / 8);
    const int base_ctas =
        std::max(1, state->batch_size * state->num_kv_heads * q_tiles);
    int target_splits = std::max(1, 128 / base_ctas);
    if (state->window_left >= 0) {
      const int max_win_blocks32 = (state->window_left + 1 + 31) / 32;
      target_splits = std::min(target_splits, std::max(1, max_win_blocks32));
    }
    state->num_splits = std::min(32, target_splits);
  }

  const std::size_t total_heads = static_cast<std::size_t>(state->batch_size) *
                                  static_cast<std::size_t>(state->num_q_heads) *
                                  static_cast<std::size_t>(state->num_splits);
  state->partial_o_bytes = AlignUp256(
      total_heads * static_cast<std::size_t>(state->head_dim) * sizeof(float));
  const std::size_t partial_lse_bytes = AlignUp256(total_heads * sizeof(float));
  state->workspace_bytes = state->partial_o_bytes + partial_lse_bytes;
  impl_ = std::move(state);
}

Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 2>::~Operator() {
  impl_.reset();
}

std::size_t Operator<FlashAttnWithKvcache, Device::Type::kNvidia,
                     2>::workspace_size_in_bytes() const {
  return impl_ ? impl_->workspace_bytes : 0;
}

void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 2>::execute(
    const Tensor& q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor>& lengths, const std::optional<Tensor>& blocks,
    const std::optional<double>& scale, const std::vector<int64_t>& window_size,
    int64_t splits, Tensor out) const {
  if (!impl_ || q.shape() != q_shape_ || q.strides() != q_strides_ ||
      k_cache.shape() != k_cache_shape_ ||
      k_cache.strides() != k_cache_strides_ ||
      v_cache.shape() != v_cache_shape_ ||
      v_cache.strides() != v_cache_strides_ || out.shape() != out_shape_ ||
      out.strides() != out_strides_ ||
      (blocks ? Tensor::Shape{blocks->shape()} : Tensor::Shape{}) !=
          block_table_shape_ ||
      (blocks ? Tensor::Strides{blocks->strides()} : Tensor::Strides{}) !=
          block_table_strides_ ||
      scale != impl_->requested_scale || window_size.size() != 2 ||
      window_size[0] != impl_->requested_window[0] ||
      window_size[1] != impl_->requested_window[1] ||
      splits != impl_->requested_splits || !lengths.has_value()) {
    std::fprintf(stderr,
                 "%s:%d (%s): NVIDIA GQA decode prepared metadata changed.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA GQA decode prepared metadata changed");
    std::abort();
  }
  if (!workspace_ || workspace_size_in_bytes_ < impl_->workspace_bytes) {
    std::fprintf(stderr,
                 "%s:%d (%s): NVIDIA GQA decode requires external workspace.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA GQA decode requires external workspace");
    std::abort();
  }

  auto* partial_o = reinterpret_cast<float*>(workspace_);
  auto* partial_lse = reinterpret_cast<float*>(
      static_cast<std::byte*>(workspace_) + impl_->partial_o_bytes);
  const auto* seqlens_ptr = reinterpret_cast<const int32_t*>(lengths->data());
  const auto* bt_ptr =
      blocks ? reinterpret_cast<const int32_t*>(blocks->data()) : nullptr;
  auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);

  if (q_dtype_ == DataType::kBFloat16) {
    DispatchHeadDim<__nv_bfloat16>(
        q.data(), k_cache.data(), v_cache.data(), seqlens_ptr, bt_ptr,
        partial_o, partial_lse, out.data(), impl_->batch_size,
        impl_->num_q_heads, impl_->num_kv_heads, impl_->head_dim,
        impl_->num_splits, impl_->block_size, impl_->max_blocks_per_seq,
        impl_->window_left, impl_->scale, impl_->q_batch_stride,
        impl_->q_head_stride, impl_->k_block_stride, impl_->k_slot_stride,
        impl_->k_head_stride, impl_->v_block_stride, impl_->v_slot_stride,
        impl_->v_head_stride, impl_->o_batch_stride, impl_->o_head_stride,
        cuda_stream);
  } else if (q_dtype_ == DataType::kFloat16) {
    DispatchHeadDim<__half>(
        q.data(), k_cache.data(), v_cache.data(), seqlens_ptr, bt_ptr,
        partial_o, partial_lse, out.data(), impl_->batch_size,
        impl_->num_q_heads, impl_->num_kv_heads, impl_->head_dim,
        impl_->num_splits, impl_->block_size, impl_->max_blocks_per_seq,
        impl_->window_left, impl_->scale, impl_->q_batch_stride,
        impl_->q_head_stride, impl_->k_block_stride, impl_->k_slot_stride,
        impl_->k_head_stride, impl_->v_block_stride, impl_->v_slot_stride,
        impl_->v_head_stride, impl_->o_batch_stride, impl_->o_head_stride,
        cuda_stream);
  } else {
    std::fprintf(stderr, "%s:%d (%s): Unsupported NVIDIA GQA decode dtype.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "Unsupported NVIDIA GQA decode dtype");
    std::abort();
  }
}

}  // namespace infini::ops
