#ifndef INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops::mars_flash_kvcache_detail {

constexpr int kMaxSplits = 128;
constexpr int kCombineWaves = 8;
constexpr int kWaveSize = 64;

__device__ __forceinline__ float Wave64ReduceSum(float val) {
  val += __shfl_xor_sync(UINT64_MAX, val, 32, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 16, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 8, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 4, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 2, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 1, 64);
  return val;
}

__device__ __forceinline__ float SubWave16ReduceSum(float val) {
  val += __shfl_xor_sync(UINT64_MAX, val, 8, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 4, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 2, 64);
  val += __shfl_xor_sync(UINT64_MAX, val, 1, 64);
  return val;
}

__device__ __forceinline__ float Wave64ReduceMax(float val) {
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 32, 64));
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 16, 64));
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 8, 64));
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 4, 64));
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 2, 64));
  val = fmaxf(val, __shfl_xor_sync(UINT64_MAX, val, 1, 64));
  return val;
}

template <typename TData, int kElems, bool kAligned>
__device__ __forceinline__ void LoadVec(const TData* __restrict__ ptr,
                                        TData (&dst)[kElems]) {
  static_assert(sizeof(TData) == 2, "ReducedFloatTypes expected");
  if constexpr (kAligned && kElems == 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    std::memcpy(dst, &v, 16);
  } else if constexpr (kAligned && kElems == 4) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    std::memcpy(dst, &v, 8);
  } else if constexpr (kAligned && kElems == 2) {
    const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(ptr);
    std::memcpy(dst, &v, 4);
  } else {
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      dst[e] = ptr[e];
    }
  }
}

template <typename TData, int kElems>
__device__ __forceinline__ void StoreVec(TData* __restrict__ ptr,
                                         const TData (&src)[kElems]) {
  static_assert(sizeof(TData) == 2, "ReducedFloatTypes expected");
  if constexpr (kElems == 8) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u) {
      uint4 v;
      std::memcpy(&v, src, 16);
      *reinterpret_cast<uint4*>(ptr) = v;
      return;
    }
  } else if constexpr (kElems == 4) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u) {
      uint2 v;
      std::memcpy(&v, src, 8);
      *reinterpret_cast<uint2*>(ptr) = v;
      return;
    }
  } else if constexpr (kElems == 2) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3u) == 0u) {
      std::uint32_t v;
      std::memcpy(&v, src, 4);
      *reinterpret_cast<std::uint32_t*>(ptr) = v;
      return;
    }
  }
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    ptr[e] = src[e];
  }
}

// V8 SubWave16 (4-Tokens-Per-Wavefront) Split-KV Kernel for aligned BF16
// head_dim in {256, 512}: Splits each 64-lane wavefront into four 16-lane
// sub-waves processing 4 KV tokens in parallel with 100% coalesced uint4 loads,
// fast BF16 bit-unpack, 4-step sub-wave shuffle reduction, and 2-step
// in-register sub-wave merge (zero shared memory, zero barriers).
template <int kHeadDim>
__global__ void PagedDecodeSplitKvSubWave16Bf16Kernel(
    float* __restrict__ partial_acc, float* __restrict__ partial_m,
    float* __restrict__ partial_l, const __hpcc_bfloat16* __restrict__ q,
    const __hpcc_bfloat16* __restrict__ k_cache,
    const __hpcc_bfloat16* __restrict__ v_cache,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ cache_seqlens, int num_heads,
    int num_kv_heads, int block_size, float scale, int window_left,
    int num_splits, std::int64_t q_stride_b, std::int64_t q_stride_h,
    std::int64_t k_stride_block, std::int64_t k_stride_slot,
    std::int64_t k_stride_head, std::int64_t v_stride_block,
    std::int64_t v_stride_slot, std::int64_t v_stride_head,
    std::int64_t bt_stride_b) {
  static_assert(kHeadDim == 256 || kHeadDim == 512,
                "SubWave16 supports hd 256/512");
  constexpr int kChunks =
      kHeadDim / 128;  // 2 for hd=256 (16 elems), 4 for hd=512 (32 elems)
  constexpr int kElems = kChunks * 8;

  const int lane = static_cast<int>(threadIdx.x);
  const int sub_id = lane >> 4;    // 0..3 (which parallel token)
  const int sub_lane = lane & 15;  // 0..15 (within token)
  const int head = static_cast<int>(blockIdx.x);
  if (head >= num_heads) return;
  const int b = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int kv_head = head / (num_heads / num_kv_heads);

  const int seq_len = static_cast<int>(cache_seqlens[b]);
  const int start_pos = (window_left >= 0 && seq_len > window_left + 1)
                            ? (seq_len - 1 - window_left)
                            : 0;
  const int span = seq_len > start_pos ? (seq_len - start_pos) : 0;
  const int chunk = (span + num_splits - 1) / num_splits;
  const int t_start = start_pos + split * chunk;
  const int t_end =
      (t_start < seq_len)
          ? ((t_start + chunk < seq_len) ? (t_start + chunk) : seq_len)
          : t_start;

  const std::size_t ml_idx =
      (static_cast<std::size_t>(b) * num_heads + head) * num_splits + split;
  if (t_start >= t_end) {
    if (lane == 0) {
      partial_m[ml_idx] = -INFINITY;
      partial_l[ml_idx] = 0.0f;
    }
    return;
  }

  const int base_off = sub_lane * 8;
  const __hpcc_bfloat16* qp = q + static_cast<std::int64_t>(b) * q_stride_b +
                              static_cast<std::int64_t>(head) * q_stride_h;
  float q_reg[kElems];
  float acc[kElems];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint4 u = *reinterpret_cast<const uint4*>(qp + base_off + c * 128);
    q_reg[8 * c + 0] = __uint_as_float(u.x << 16);
    q_reg[8 * c + 1] = __uint_as_float(u.x & 0xFFFF0000u);
    q_reg[8 * c + 2] = __uint_as_float(u.y << 16);
    q_reg[8 * c + 3] = __uint_as_float(u.y & 0xFFFF0000u);
    q_reg[8 * c + 4] = __uint_as_float(u.z << 16);
    q_reg[8 * c + 5] = __uint_as_float(u.z & 0xFFFF0000u);
    q_reg[8 * c + 6] = __uint_as_float(u.w << 16);
    q_reg[8 * c + 7] = __uint_as_float(u.w & 0xFFFF0000u);
  }
#pragma unroll
  for (int e = 0; e < kElems; ++e) acc[e] = 0.0f;

  float m = -INFINITY;
  float l = 0.0f;

  const std::int32_t* bt_row =
      block_table + static_cast<std::int64_t>(b) * bt_stride_b;
  const std::int64_t k_head_off =
      static_cast<std::int64_t>(kv_head) * k_stride_head;
  const std::int64_t v_head_off =
      static_cast<std::int64_t>(kv_head) * v_stride_head;
  const float scale_log2e = scale * 1.4426950408889634074f;

  int blk_idx = t_start / block_size;
  int slot_start = t_start - blk_idx * block_size;
  int remaining = t_end - t_start;

  while (remaining > 0) {
    const int n_in_blk = (block_size - slot_start < remaining)
                             ? (block_size - slot_start)
                             : remaining;
    const std::int64_t phys_blk = static_cast<std::int64_t>(bt_row[blk_idx]);
    const __hpcc_bfloat16* k_blk =
        k_cache + phys_blk * k_stride_block +
        static_cast<std::int64_t>(slot_start) * k_stride_slot + k_head_off;
    const __hpcc_bfloat16* v_blk =
        v_cache + phys_blk * v_stride_block +
        static_cast<std::int64_t>(slot_start) * v_stride_slot + v_head_off;

    for (int s_base = 0; s_base < n_in_blk; s_base += 4) {
      const int s_i = s_base + sub_id;
      if (s_i < n_in_blk) {
        const __hpcc_bfloat16* kp =
            k_blk + static_cast<std::int64_t>(s_i) * k_stride_slot;
        const __hpcc_bfloat16* vp =
            v_blk + static_cast<std::int64_t>(s_i) * v_stride_slot;
        uint4 uk[kChunks], uv[kChunks];
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          uk[c] = *reinterpret_cast<const uint4*>(kp + base_off + c * 128);
          uv[c] = *reinterpret_cast<const uint4*>(vp + base_off + c * 128);
        }
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          d0 = fmaf(q_reg[8 * c + 0], __uint_as_float(uk[c].x << 16), d0);
          d1 = fmaf(q_reg[8 * c + 1], __uint_as_float(uk[c].x & 0xFFFF0000u),
                    d1);
          d0 = fmaf(q_reg[8 * c + 2], __uint_as_float(uk[c].y << 16), d0);
          d1 = fmaf(q_reg[8 * c + 3], __uint_as_float(uk[c].y & 0xFFFF0000u),
                    d1);
          d0 = fmaf(q_reg[8 * c + 4], __uint_as_float(uk[c].z << 16), d0);
          d1 = fmaf(q_reg[8 * c + 5], __uint_as_float(uk[c].z & 0xFFFF0000u),
                    d1);
          d0 = fmaf(q_reg[8 * c + 6], __uint_as_float(uk[c].w << 16), d0);
          d1 = fmaf(q_reg[8 * c + 7], __uint_as_float(uk[c].w & 0xFFFF0000u),
                    d1);
        }
        const float sc = SubWave16ReduceSum(d0 + d1) * scale_log2e;
        const float m_new = fmaxf(m, sc);
        const float eo = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
        const float p = exp2f(sc - m_new);
        l = fmaf(l, eo, p);
        m = m_new;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          acc[8 * c + 0] =
              fmaf(acc[8 * c + 0], eo, __uint_as_float(uv[c].x << 16) * p);
          acc[8 * c + 1] = fmaf(acc[8 * c + 1], eo,
                                __uint_as_float(uv[c].x & 0xFFFF0000u) * p);
          acc[8 * c + 2] =
              fmaf(acc[8 * c + 2], eo, __uint_as_float(uv[c].y << 16) * p);
          acc[8 * c + 3] = fmaf(acc[8 * c + 3], eo,
                                __uint_as_float(uv[c].y & 0xFFFF0000u) * p);
          acc[8 * c + 4] =
              fmaf(acc[8 * c + 4], eo, __uint_as_float(uv[c].z << 16) * p);
          acc[8 * c + 5] = fmaf(acc[8 * c + 5], eo,
                                __uint_as_float(uv[c].z & 0xFFFF0000u) * p);
          acc[8 * c + 6] =
              fmaf(acc[8 * c + 6], eo, __uint_as_float(uv[c].w << 16) * p);
          acc[8 * c + 7] = fmaf(acc[8 * c + 7], eo,
                                __uint_as_float(uv[c].w & 0xFFFF0000u) * p);
        }
      }
    }
    remaining -= n_in_blk;
    ++blk_idx;
    slot_start = 0;
  }

  // Merge 4 sub-waves in-register via 2 shuffle steps (xor 32, xor 16).
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int delta = (step == 0) ? 32 : 16;
    const float mo = __shfl_xor_sync(UINT64_MAX, m, delta, 64);
    const float lo = __shfl_xor_sync(UINT64_MAX, l, delta, 64);
    const float mn = fmaxf(m, mo);
    const float ws = (l > 0.0f) ? exp2f(m - mn) : 0.0f;
    const float wo = (lo > 0.0f) ? exp2f(mo - mn) : 0.0f;
    l = l * ws + lo * wo;
    m = mn;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const float ao = __shfl_xor_sync(UINT64_MAX, acc[e], delta, 64);
      acc[e] = fmaf(acc[e], ws, ao * wo);
    }
  }

  if (sub_id == 0) {
    float* oa = partial_acc + ml_idx * kHeadDim;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      *reinterpret_cast<float4*>(oa + base_off + c * 128) = make_float4(
          acc[8 * c + 0], acc[8 * c + 1], acc[8 * c + 2], acc[8 * c + 3]);
      *reinterpret_cast<float4*>(oa + base_off + c * 128 + 4) = make_float4(
          acc[8 * c + 4], acc[8 * c + 5], acc[8 * c + 6], acc[8 * c + 7]);
    }
    if (sub_lane == 0) {
      partial_m[ml_idx] = m;
      partial_l[ml_idx] = l;
    }
  }
}

// Generic GQA Register-Shared 2-Token Unrolled Split-KV Kernel (for FP16 /
// hd=64,128 / unaligned).
template <typename TData, int kHeadDim, int kQGroup, bool kAligned>
__global__ void PagedDecodeSplitKvGqaKernel(
    float* __restrict__ partial_acc, float* __restrict__ partial_m,
    float* __restrict__ partial_l, const TData* __restrict__ q,
    const TData* __restrict__ k_cache, const TData* __restrict__ v_cache,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ cache_seqlens, int num_heads,
    int num_kv_heads, int block_size, float scale, int window_left,
    int num_splits, std::int64_t q_stride_b, std::int64_t q_stride_h,
    std::int64_t k_stride_block, std::int64_t k_stride_slot,
    std::int64_t k_stride_head, std::int64_t v_stride_block,
    std::int64_t v_stride_slot, std::int64_t v_stride_head,
    std::int64_t bt_stride_b) {
  static_assert(kHeadDim % kWaveSize == 0, "kHeadDim must be multiple of 64");
  constexpr int kElems = kHeadDim / kWaveSize;

  const int lane = static_cast<int>(threadIdx.x);
  const int head0 = static_cast<int>(blockIdx.x) * kQGroup;
  if (head0 >= num_heads) return;
  const int b = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int lane_off = lane * kElems;

  const int kv_group = num_heads / num_kv_heads;
  const int kv_head = head0 / kv_group;

  const int seq_len = static_cast<int>(cache_seqlens[b]);
  const int start_pos = (window_left >= 0 && seq_len > window_left + 1)
                            ? (seq_len - 1 - window_left)
                            : 0;
  const int span = seq_len > start_pos ? (seq_len - start_pos) : 0;
  const int chunk = (span + num_splits - 1) / num_splits;
  const int t_start = start_pos + split * chunk;
  const int t_end =
      (t_start < seq_len)
          ? ((t_start + chunk < seq_len) ? (t_start + chunk) : seq_len)
          : t_start;

  if (t_start >= t_end) {
    if (lane == 0) {
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        const std::size_t ml_idx =
            (static_cast<std::size_t>(b) * num_heads + (head0 + qg)) *
                num_splits +
            split;
        partial_m[ml_idx] = -INFINITY;
        partial_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  float q_reg[kQGroup][kElems];
  float acc_reg[kQGroup][kElems];
  float m[kQGroup];
  float l[kQGroup];

  const TData* q_base =
      q + static_cast<std::int64_t>(b) * q_stride_b + lane_off;
#pragma unroll
  for (int qg = 0; qg < kQGroup; ++qg) {
    TData q_raw[kElems];
    LoadVec<TData, kElems, kAligned>(
        q_base + static_cast<std::int64_t>(head0 + qg) * q_stride_h, q_raw);
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      q_reg[qg][e] =
          Caster<Device::Type::kMars>::template Cast<float>(q_raw[e]);
      acc_reg[qg][e] = 0.0f;
    }
    m[qg] = -INFINITY;
    l[qg] = 0.0f;
  }

  const std::int32_t* bt_row =
      block_table + static_cast<std::int64_t>(b) * bt_stride_b;
  const std::int64_t k_head_off =
      static_cast<std::int64_t>(kv_head) * k_stride_head + lane_off;
  const std::int64_t v_head_off =
      static_cast<std::int64_t>(kv_head) * v_stride_head + lane_off;

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = scale * kLog2E;

  int blk_idx = t_start / block_size;
  int slot_start = t_start - blk_idx * block_size;
  int remaining = t_end - t_start;

  while (remaining > 0) {
    const int n_in_blk = (block_size - slot_start < remaining)
                             ? (block_size - slot_start)
                             : remaining;
    const std::int64_t phys_blk = static_cast<std::int64_t>(bt_row[blk_idx]);
    const TData* k_ptr = k_cache + phys_blk * k_stride_block +
                         static_cast<std::int64_t>(slot_start) * k_stride_slot +
                         k_head_off;
    const TData* v_ptr = v_cache + phys_blk * v_stride_block +
                         static_cast<std::int64_t>(slot_start) * v_stride_slot +
                         v_head_off;

    int s_i = 0;
    for (; s_i + 1 < n_in_blk; s_i += 2) {
      TData k0_raw[kElems], k1_raw[kElems];
      TData v0_raw[kElems], v1_raw[kElems];
      LoadVec<TData, kElems, kAligned>(k_ptr, k0_raw);
      LoadVec<TData, kElems, kAligned>(k_ptr + k_stride_slot, k1_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr, v0_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr + v_stride_slot, v1_raw);
      k_ptr += 2 * k_stride_slot;
      v_ptr += 2 * v_stride_slot;

      float k0_f[kElems], k1_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        k0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k0_raw[e]);
        k1_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k1_raw[e]);
      }

      float exp_old[kQGroup], w0[kQGroup], w1[kQGroup];
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          dot0 = fmaf(q_reg[qg][e], k0_f[e], dot0);
          dot1 = fmaf(q_reg[qg][e], k1_f[e], dot1);
        }
        const float s0 = Wave64ReduceSum(dot0) * scale_log2e;
        const float s1 = Wave64ReduceSum(dot1) * scale_log2e;
        const float m_new = fmaxf(m[qg], fmaxf(s0, s1));
        const float eo = (l[qg] > 0.0f) ? exp2f(m[qg] - m_new) : 0.0f;
        const float p0 = exp2f(s0 - m_new);
        const float p1 = exp2f(s1 - m_new);
        l[qg] = fmaf(l[qg], eo, p0 + p1);
        m[qg] = m_new;
        exp_old[qg] = eo;
        w0[qg] = p0;
        w1[qg] = p1;
      }

      float v0_f[kElems], v1_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        v0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v0_raw[e]);
        v1_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v1_raw[e]);
      }

#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        const float eo = exp_old[qg];
        const float p0 = w0[qg];
        const float p1 = w1[qg];
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          acc_reg[qg][e] =
              fmaf(acc_reg[qg][e], eo, fmaf(v0_f[e], p0, v1_f[e] * p1));
        }
      }
    }

    if (s_i < n_in_blk) {
      TData k0_raw[kElems], v0_raw[kElems];
      LoadVec<TData, kElems, kAligned>(k_ptr, k0_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr, v0_raw);
      float k0_f[kElems], v0_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        k0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k0_raw[e]);
        v0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v0_raw[e]);
      }
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        float dot0 = 0.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          dot0 = fmaf(q_reg[qg][e], k0_f[e], dot0);
        }
        const float s0 = Wave64ReduceSum(dot0) * scale_log2e;
        const float m_new = fmaxf(m[qg], s0);
        const float eo = (l[qg] > 0.0f) ? exp2f(m[qg] - m_new) : 0.0f;
        const float p0 = exp2f(s0 - m_new);
        l[qg] = fmaf(l[qg], eo, p0);
        m[qg] = m_new;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          acc_reg[qg][e] = fmaf(acc_reg[qg][e], eo, v0_f[e] * p0);
        }
      }
    }

    remaining -= n_in_blk;
    ++blk_idx;
    slot_start = 0;
  }

#pragma unroll
  for (int qg = 0; qg < kQGroup; ++qg) {
    const std::size_t ml_idx =
        (static_cast<std::size_t>(b) * num_heads + (head0 + qg)) * num_splits +
        split;
    float* out_acc = partial_acc + ml_idx * kHeadDim + lane_off;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      out_acc[e] = acc_reg[qg][e];
    }
    if (lane == 0) {
      partial_m[ml_idx] = m[qg];
      partial_l[ml_idx] = l[qg];
    }
  }
}

// V8 8-Wave (512-thread) float4-Vectorized Parallel Combine Kernel:
template <typename TData, int kHeadDim>
__global__ void PagedDecodeCombineWaveKernel(
    TData* __restrict__ out, const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    int num_heads, int num_splits, std::int64_t o_stride_b,
    std::int64_t o_stride_h) {
  constexpr int kElems = kHeadDim / kWaveSize;
  const int head = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane_off = lane * kElems;

  const std::size_t base_ml =
      (static_cast<std::size_t>(b) * num_heads + head) * num_splits;

  __shared__ float s_w[kMaxSplits];
  __shared__ float s_wave_max[2];
  __shared__ float s_wave_l[2];
  __shared__ float s_acc[kCombineWaves][kHeadDim];

  float total_l = 0.0f;
  if (num_splits <= kWaveSize) {
    if (wave == 0) {
      const float ls = (lane < num_splits) ? partial_l[base_ml + lane] : 0.0f;
      const float ms = (ls > 0.0f) ? partial_m[base_ml + lane] : -INFINITY;
      const float max_m = Wave64ReduceMax(ms);
      const float w = (ls > 0.0f) ? exp2f(ms - max_m) : 0.0f;
      if (lane < num_splits) s_w[lane] = w;
      const float wl = Wave64ReduceSum(ls * w);
      if (lane == 0) s_wave_l[0] = wl;
    }
    __syncthreads();
    total_l = s_wave_l[0];
  } else {
    float ms = -INFINITY;
    float ls = 0.0f;
    if (tid < num_splits) {
      ls = partial_l[base_ml + tid];
      if (ls > 0.0f) {
        ms = partial_m[base_ml + tid];
      }
    }
    if (wave < 2) {
      const float wm = Wave64ReduceMax(ms);
      if (lane == 0) s_wave_max[wave] = wm;
    }
    __syncthreads();

    const float max_m = fmaxf(s_wave_max[0], s_wave_max[1]);
    if (wave < 2) {
      const float w =
          (tid < num_splits && ls > 0.0f) ? exp2f(ms - max_m) : 0.0f;
      if (tid < num_splits) s_w[tid] = w;
      const float wl = Wave64ReduceSum(ls * w);
      if (lane == 0) s_wave_l[wave] = wl;
    }
    __syncthreads();

    total_l = s_wave_l[0] + s_wave_l[1];
  }

  if constexpr (kElems == 4 || kElems == 8) {
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = wave; s < num_splits; s += kCombineWaves) {
      const float w = s_w[s];
      if (w > 0.0f) {
        const float* p_acc = partial_acc + (base_ml + s) * kHeadDim + lane_off;
        const float4 v0 = *reinterpret_cast<const float4*>(p_acc);
        a0.x = fmaf(v0.x, w, a0.x);
        a0.y = fmaf(v0.y, w, a0.y);
        a0.z = fmaf(v0.z, w, a0.z);
        a0.w = fmaf(v0.w, w, a0.w);
        if constexpr (kElems == 8) {
          const float4 v1 = *reinterpret_cast<const float4*>(p_acc + 4);
          a1.x = fmaf(v1.x, w, a1.x);
          a1.y = fmaf(v1.y, w, a1.y);
          a1.z = fmaf(v1.z, w, a1.z);
          a1.w = fmaf(v1.w, w, a1.w);
        }
      }
    }
    *reinterpret_cast<float4*>(&s_acc[wave][lane_off]) = a0;
    if constexpr (kElems == 8) {
      *reinterpret_cast<float4*>(&s_acc[wave][lane_off + 4]) = a1;
    }
  } else {
    float acc[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) acc[e] = 0.0f;
    for (int s = wave; s < num_splits; s += kCombineWaves) {
      const float w = s_w[s];
      if (w > 0.0f) {
        const float* p_acc = partial_acc + (base_ml + s) * kHeadDim + lane_off;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          acc[e] = fmaf(p_acc[e], w, acc[e]);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      s_acc[wave][lane_off + e] = acc[e];
    }
  }
  __syncthreads();

  if (wave == 0) {
    const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    TData out_raw[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const float sum = ((s_acc[0][lane_off + e] + s_acc[1][lane_off + e]) +
                         (s_acc[2][lane_off + e] + s_acc[3][lane_off + e])) +
                        ((s_acc[4][lane_off + e] + s_acc[5][lane_off + e]) +
                         (s_acc[6][lane_off + e] + s_acc[7][lane_off + e]));
      out_raw[e] =
          Caster<Device::Type::kMars>::template Cast<TData>(sum * inv_l);
    }
    TData* out_ptr = out + static_cast<std::int64_t>(b) * o_stride_b +
                     static_cast<std::int64_t>(head) * o_stride_h + lane_off;
    StoreVec<TData, kElems>(out_ptr, out_raw);
  }
}

template <typename TData, int kHeadDim, int kQGroup, bool kAligned>
__global__ void PagedDecodeSinglePassGqaKernel(
    TData* __restrict__ out, const TData* __restrict__ q,
    const TData* __restrict__ k_cache, const TData* __restrict__ v_cache,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ cache_seqlens, int num_heads,
    int num_kv_heads, int block_size, float scale, int window_left,
    std::int64_t q_stride_b, std::int64_t q_stride_h, std::int64_t o_stride_b,
    std::int64_t o_stride_h, std::int64_t k_stride_block,
    std::int64_t k_stride_slot, std::int64_t k_stride_head,
    std::int64_t v_stride_block, std::int64_t v_stride_slot,
    std::int64_t v_stride_head, std::int64_t bt_stride_b) {
  constexpr int kElems = kHeadDim / kWaveSize;
  const int head0 = static_cast<int>(blockIdx.x) * kQGroup;
  if (head0 >= num_heads) return;
  const int b = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_off = lane * kElems;

  const int kv_group = num_heads / num_kv_heads;
  const int kv_head = head0 / kv_group;
  const int seq_len = static_cast<int>(cache_seqlens[b]);
  const int start_pos = (window_left >= 0 && seq_len > window_left + 1)
                            ? (seq_len - 1 - window_left)
                            : 0;

  TData* o_base = out + static_cast<std::int64_t>(b) * o_stride_b + lane_off;
  if (seq_len <= start_pos) {
    TData zeros[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      zeros[e] = Caster<Device::Type::kMars>::template Cast<TData>(0.0f);
    }
#pragma unroll
    for (int qg = 0; qg < kQGroup; ++qg) {
      StoreVec<TData, kElems>(
          o_base + static_cast<std::int64_t>(head0 + qg) * o_stride_h, zeros);
    }
    return;
  }

  float q_reg[kQGroup][kElems];
  float acc_reg[kQGroup][kElems];
  float m[kQGroup];
  float l[kQGroup];
  const TData* q_base =
      q + static_cast<std::int64_t>(b) * q_stride_b + lane_off;
#pragma unroll
  for (int qg = 0; qg < kQGroup; ++qg) {
    TData q_raw[kElems];
    LoadVec<TData, kElems, kAligned>(
        q_base + static_cast<std::int64_t>(head0 + qg) * q_stride_h, q_raw);
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      q_reg[qg][e] =
          Caster<Device::Type::kMars>::template Cast<float>(q_raw[e]);
      acc_reg[qg][e] = 0.0f;
    }
    m[qg] = -INFINITY;
    l[qg] = 0.0f;
  }

  const std::int32_t* bt_row =
      block_table + static_cast<std::int64_t>(b) * bt_stride_b;
  const std::int64_t k_head_off =
      static_cast<std::int64_t>(kv_head) * k_stride_head + lane_off;
  const std::int64_t v_head_off =
      static_cast<std::int64_t>(kv_head) * v_stride_head + lane_off;

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = scale * kLog2E;
  int blk_idx = start_pos / block_size;
  int slot_start = start_pos - blk_idx * block_size;
  int remaining = seq_len - start_pos;

  while (remaining > 0) {
    const int n_in_blk = (block_size - slot_start < remaining)
                             ? (block_size - slot_start)
                             : remaining;
    const std::int64_t phys_blk = static_cast<std::int64_t>(bt_row[blk_idx]);
    const TData* k_ptr = k_cache + phys_blk * k_stride_block +
                         static_cast<std::int64_t>(slot_start) * k_stride_slot +
                         k_head_off;
    const TData* v_ptr = v_cache + phys_blk * v_stride_block +
                         static_cast<std::int64_t>(slot_start) * v_stride_slot +
                         v_head_off;

    int s_i = 0;
    for (; s_i + 1 < n_in_blk; s_i += 2) {
      TData k0_raw[kElems], k1_raw[kElems], v0_raw[kElems], v1_raw[kElems];
      LoadVec<TData, kElems, kAligned>(k_ptr, k0_raw);
      LoadVec<TData, kElems, kAligned>(k_ptr + k_stride_slot, k1_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr, v0_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr + v_stride_slot, v1_raw);
      k_ptr += 2 * k_stride_slot;
      v_ptr += 2 * v_stride_slot;

      float k0_f[kElems], k1_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        k0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k0_raw[e]);
        k1_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k1_raw[e]);
      }

      float exp_old[kQGroup], w0[kQGroup], w1[kQGroup];
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          dot0 = fmaf(q_reg[qg][e], k0_f[e], dot0);
          dot1 = fmaf(q_reg[qg][e], k1_f[e], dot1);
        }
        const float s0 = Wave64ReduceSum(dot0) * scale_log2e;
        const float s1 = Wave64ReduceSum(dot1) * scale_log2e;
        const float m_new = fmaxf(m[qg], fmaxf(s0, s1));
        const float eo = (l[qg] > 0.0f) ? exp2f(m[qg] - m_new) : 0.0f;
        const float p0 = exp2f(s0 - m_new);
        const float p1 = exp2f(s1 - m_new);
        l[qg] = fmaf(l[qg], eo, p0 + p1);
        m[qg] = m_new;
        exp_old[qg] = eo;
        w0[qg] = p0;
        w1[qg] = p1;
      }

      float v0_f[kElems], v1_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        v0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v0_raw[e]);
        v1_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v1_raw[e]);
      }
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        const float eo = exp_old[qg];
        const float p0 = w0[qg];
        const float p1 = w1[qg];
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          acc_reg[qg][e] =
              fmaf(acc_reg[qg][e], eo, fmaf(v0_f[e], p0, v1_f[e] * p1));
        }
      }
    }
    if (s_i < n_in_blk) {
      TData k0_raw[kElems], v0_raw[kElems];
      LoadVec<TData, kElems, kAligned>(k_ptr, k0_raw);
      LoadVec<TData, kElems, kAligned>(v_ptr, v0_raw);
      float k0_f[kElems], v0_f[kElems];
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        k0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(k0_raw[e]);
        v0_f[e] = Caster<Device::Type::kMars>::template Cast<float>(v0_raw[e]);
      }
#pragma unroll
      for (int qg = 0; qg < kQGroup; ++qg) {
        float dot0 = 0.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          dot0 = fmaf(q_reg[qg][e], k0_f[e], dot0);
        }
        const float s0 = Wave64ReduceSum(dot0) * scale_log2e;
        const float m_new = fmaxf(m[qg], s0);
        const float eo = (l[qg] > 0.0f) ? exp2f(m[qg] - m_new) : 0.0f;
        const float p0 = exp2f(s0 - m_new);
        l[qg] = fmaf(l[qg], eo, p0);
        m[qg] = m_new;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          acc_reg[qg][e] = fmaf(acc_reg[qg][e], eo, v0_f[e] * p0);
        }
      }
    }
    remaining -= n_in_blk;
    ++blk_idx;
    slot_start = 0;
  }

#pragma unroll
  for (int qg = 0; qg < kQGroup; ++qg) {
    const float inv_l = (l[qg] > 0.0f) ? (1.0f / l[qg]) : 0.0f;
    TData out_raw[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      out_raw[e] = Caster<Device::Type::kMars>::template Cast<TData>(
          acc_reg[qg][e] * inv_l);
    }
    StoreVec<TData, kElems>(
        o_base + static_cast<std::int64_t>(head0 + qg) * o_stride_h, out_raw);
  }
}

}  // namespace infini::ops::mars_flash_kvcache_detail

#define INFINI_MARS_KVCACHE_PARAMS(Lengths)                                \
  const Tensor q, Tensor k_cache, Tensor v_cache,                          \
      const std::optional<Tensor> k, const std::optional<Tensor> v,        \
      const std::optional<Tensor> rotary_cos,                              \
      const std::optional<Tensor> rotary_sin, const Lengths cache_seqlens, \
      const std::optional<Tensor> cache_batch_idx,                         \
      const std::optional<Tensor> cache_leftpad,                           \
      const std::optional<Tensor> block_table,                             \
      const std::optional<Tensor> alibi_slopes,                            \
      const std::optional<double> softmax_scale, const bool causal,        \
      const std::vector<int64_t> window_size, const double softcap,        \
      const bool rotary_interleaved, const int64_t num_splits,             \
      const bool return_softmax_lse, Tensor out,                           \
      std::optional<Tensor> softmax_lse

#define INFINI_MARS_KVCACHE_VALUES                                     \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMars, 0>
    : public FlashAttnWithKvcache {
 public:
  template <typename Lengths>
  static bool supports(INFINI_MARS_KVCACHE_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;
    } else {
      if (!FlashAttnWithKvcache::supports(INFINI_MARS_KVCACHE_VALUES)) {
        return false;
      }
      if (k || v || rotary_cos || rotary_sin || cache_batch_idx ||
          cache_leftpad || alibi_slopes || return_softmax_lse ||
          !cache_seqlens || !block_table) {
        return false;
      }
      if (softcap != 0.0 || !causal) return false;
      if (window_size.size() != 2) return false;
      const bool global_win = (window_size[0] == -1 && window_size[1] == -1);
      const bool sliding_win = (window_size[0] >= 0 && window_size[1] == 0);
      if (!global_win && !sliding_win) return false;
      if (q.ndim() != 4 || k_cache.ndim() != 4 || v_cache.ndim() != 4 ||
          out.ndim() != 4 || block_table->ndim() != 2 ||
          cache_seqlens->ndim() != 1) {
        return false;
      }
      if (q.size(1) != 1) return false;
      if (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16) {
        return false;
      }
      if (k_cache.dtype() != q.dtype() || v_cache.dtype() != q.dtype() ||
          out.dtype() != q.dtype()) {
        return false;
      }
      if (block_table->dtype() != DataType::kInt32 ||
          cache_seqlens->dtype() != DataType::kInt32) {
        return false;
      }
      const auto head_dim = q.size(3);
      if (head_dim != 64 && head_dim != 128 && head_dim != 256 &&
          head_dim != 512) {
        return false;
      }
      if (k_cache.size(3) != head_dim || v_cache.size(3) != head_dim ||
          out.size(3) != head_dim) {
        return false;
      }
      if (q.stride(3) != 1 || k_cache.stride(3) != 1 ||
          v_cache.stride(3) != 1 || out.stride(3) != 1 ||
          block_table->stride(1) != 1 || !cache_seqlens->IsContiguous()) {
        return false;
      }
      const auto num_heads = q.size(2);
      const auto num_kv_heads = k_cache.size(2);
      if (num_kv_heads == 0 || (num_heads % num_kv_heads) != 0 ||
          v_cache.size(2) != num_kv_heads) {
        return false;
      }
      return true;
    }
  }

  template <typename Lengths>
  static bool supports(const Config& config,
                       INFINI_MARS_KVCACHE_PARAMS(Lengths)) {
    (void)config;
    return supports(INFINI_MARS_KVCACHE_VALUES);
  }

  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }
  static bool supports(const Config&, const Tensor, Tensor, Tensor, Tensor) {
    return false;
  }

  template <typename Lengths>
  Operator(INFINI_MARS_KVCACHE_PARAMS(Lengths))
      : Operator(Config{}, INFINI_MARS_KVCACHE_VALUES) {}

  template <typename Lengths>
  Operator(const Config& config, INFINI_MARS_KVCACHE_PARAMS(Lengths))
      : FlashAttnWithKvcache{checked_q(config, INFINI_MARS_KVCACHE_VALUES),
                             k_cache,
                             v_cache,
                             k,
                             v,
                             rotary_cos,
                             rotary_sin,
                             cache_seqlens,
                             cache_batch_idx,
                             cache_leftpad,
                             block_table,
                             alibi_slopes,
                             softmax_scale,
                             causal,
                             window_size,
                             softcap,
                             rotary_interleaved,
                             num_splits,
                             return_softmax_lse,
                             out,
                             softmax_lse} {
    if constexpr (std::is_same_v<Lengths, std::optional<Tensor>>) {
      num_heads_ = static_cast<int>(q.size(2));
      num_kv_heads_ = static_cast<int>(k_cache.size(2));
      head_dim_ = static_cast<int>(q.size(3));
      block_size_ = static_cast<int>(k_cache.size(1));
      window_left_ =
          (window_size[0] >= 0) ? static_cast<int>(window_size[0]) : -1;
      scale_ = static_cast<float>(softmax_scale.value_or(
          1.0 / std::sqrt(static_cast<double>(head_dim_))));

      q_stride_b_ = static_cast<std::int64_t>(q.stride(0));
      q_stride_h_ = static_cast<std::int64_t>(q.stride(2));
      o_stride_b_ = static_cast<std::int64_t>(out.stride(0));
      o_stride_h_ = static_cast<std::int64_t>(out.stride(2));
      k_stride_block_ = static_cast<std::int64_t>(k_cache.stride(0));
      k_stride_slot_ = static_cast<std::int64_t>(k_cache.stride(1));
      k_stride_head_ = static_cast<std::int64_t>(k_cache.stride(2));
      v_stride_block_ = static_cast<std::int64_t>(v_cache.stride(0));
      v_stride_slot_ = static_cast<std::int64_t>(v_cache.stride(1));
      v_stride_head_ = static_cast<std::int64_t>(v_cache.stride(2));
      bt_stride_b_ = static_cast<std::int64_t>(block_table->stride(0));

      const int kv_group = num_heads_ / num_kv_heads_;
      if (head_dim_ <= 256) {
        q_group_ = (kv_group % 4 == 0) ? 4 : ((kv_group % 2 == 0) ? 2 : 1);
      } else {
        q_group_ = (kv_group % 2 == 0) ? 2 : 1;
      }

      const auto bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
      std::size_t max_kv = block_table->size(1) * k_cache.size(1);
      if (bound > 0 && static_cast<std::size_t>(bound) < max_kv) {
        max_kv = static_cast<std::size_t>(bound);
      }
      if (window_left_ >= 0 &&
          static_cast<std::size_t>(window_left_) + 1 < max_kv) {
        max_kv = static_cast<std::size_t>(window_left_) + 1;
      }

      if (num_splits > 0) {
        effective_splits_ =
            std::min<int>(static_cast<int>(num_splits),
                          mars_flash_kvcache_detail::kMaxSplits);
      } else {
        const std::size_t total_heads =
            batch_size_ * static_cast<std::size_t>(num_heads_);
        if (q_dtype_ == DataType::kBFloat16 &&
            (head_dim_ == 256 || head_dim_ == 512)) {
          // Tuned for SubWave16 (4 tokens/wave, 1 head/block):
          if (max_kv <= 64 || total_heads >= 128) {
            effective_splits_ = 1;
          } else if (total_heads <= 16) {
            effective_splits_ =
                (max_kv > 1024) ? 64 : ((max_kv >= 256) ? 32 : 16);
          } else {
            effective_splits_ = (max_kv >= 256) ? 32 : 16;
          }
        } else {
          const std::size_t num_q_groups =
              batch_size_ * static_cast<std::size_t>(num_heads_ / q_group_);
          if (max_kv <= 64 || num_q_groups >= 64) {
            effective_splits_ = 1;
          } else if (num_q_groups <= 4) {
            effective_splits_ =
                (max_kv >= 1024) ? 128 : ((max_kv >= 512) ? 64 : 32);
          } else if (num_q_groups <= 16) {
            effective_splits_ = (max_kv >= 1024) ? 64 : 32;
          } else {
            effective_splits_ = 16;
          }
        }
      }

      if (effective_splits_ > 1) {
        const std::size_t n = batch_size_ *
                              static_cast<std::size_t>(num_heads_) *
                              static_cast<std::size_t>(effective_splits_);
        workspace_bytes_ =
            n * (static_cast<std::size_t>(head_dim_) + 2) * sizeof(float);
      } else {
        workspace_bytes_ = 0;
      }
    }
  }

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache, Tensor out)
      : Operator(Config{}, q, k_cache, v_cache, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt, std::optional<Tensor>{},
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, false, {-1, -1}, 0.0, true, 0, false, out,
                 std::nullopt) {}

  Operator(const Config& config, const Tensor q, Tensor k_cache, Tensor v_cache,
           Tensor out)
      : Operator(config, q, k_cache, v_cache, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt, std::optional<Tensor>{},
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, false, {-1, -1}, 0.0, true, 0, false, out,
                 std::nullopt) {}

  using FlashAttnWithKvcache::operator();

  bool capture_safe() const override { return true; }

  std::size_t workspace_size_in_bytes() const override {
    return workspace_bytes_;
  }

  void operator()(INFINI_MARS_KVCACHE_PARAMS(int64_t)) const override {
    throw std::invalid_argument(
        "Mars native FlashAttnWithKvcache requires device cache_seqlens "
        "tensor");
  }

  void operator()(
      INFINI_MARS_KVCACHE_PARAMS(std::optional<Tensor>)) const override {
    (void)k;
    (void)v;
    (void)rotary_cos;
    (void)rotary_sin;
    (void)cache_batch_idx;
    (void)cache_leftpad;
    (void)alibi_slopes;
    (void)softmax_scale;
    (void)causal;
    (void)window_size;
    (void)softcap;
    (void)rotary_interleaved;
    (void)num_splits;
    (void)return_softmax_lse;
    (void)softmax_lse;

    if (batch_size_ == 0 || num_heads_ == 0) return;

    auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
        stream_ ? stream_ : nullptr);
    const bool use_split = (effective_splits_ > 1 && workspace_ != nullptr &&
                            workspace_size_in_bytes_ >= workspace_bytes_);

    const bool align16 =
        ((reinterpret_cast<std::uintptr_t>(q.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(k_cache.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(v_cache.data()) & 15u) == 0u) &&
        ((q_stride_b_ & 7) == 0) && ((q_stride_h_ & 7) == 0) &&
        ((k_stride_block_ & 7) == 0) && ((k_stride_slot_ & 7) == 0) &&
        ((k_stride_head_ & 7) == 0) && ((v_stride_block_ & 7) == 0) &&
        ((v_stride_slot_ & 7) == 0) && ((v_stride_head_ & 7) == 0);

    // V8 Fast Path: BF16 aligned head_dim 256/512 -> SubWave16 (4 tokens/wave)
    // + float4 8-wave Combine!
    if (use_split && align16 && q_dtype_ == DataType::kBFloat16 &&
        (head_dim_ == 256 || head_dim_ == 512)) {
      const auto* q_ptr = reinterpret_cast<const __hpcc_bfloat16*>(q.data());
      const auto* k_ptr =
          reinterpret_cast<const __hpcc_bfloat16*>(k_cache.data());
      const auto* v_ptr =
          reinterpret_cast<const __hpcc_bfloat16*>(v_cache.data());
      const auto* bt_ptr =
          reinterpret_cast<const std::int32_t*>(block_table->data());
      const auto* seq_ptr =
          reinterpret_cast<const std::int32_t*>(cache_seqlens->data());
      auto* o_ptr = reinterpret_cast<__hpcc_bfloat16*>(out.data());
      const std::size_t n = batch_size_ * static_cast<std::size_t>(num_heads_) *
                            static_cast<std::size_t>(effective_splits_);
      float* ws = static_cast<float*>(workspace_);
      float* partial_acc = ws;
      float* partial_m = partial_acc + n * static_cast<std::size_t>(head_dim_);
      float* partial_l = partial_m + n;

      dim3 grid_split(static_cast<unsigned>(num_heads_),
                      static_cast<unsigned>(batch_size_),
                      static_cast<unsigned>(effective_splits_));
      dim3 grid_combine(static_cast<unsigned>(num_heads_),
                        static_cast<unsigned>(batch_size_));
      constexpr int kWave = mars_flash_kvcache_detail::kWaveSize;
      constexpr int kCThreads =
          kWave * mars_flash_kvcache_detail::kCombineWaves;
      if (head_dim_ == 256) {
        mars_flash_kvcache_detail::PagedDecodeSplitKvSubWave16Bf16Kernel<256>
            <<<grid_split, kWave, 0, stream>>>(
                partial_acc, partial_m, partial_l, q_ptr, k_ptr, v_ptr, bt_ptr,
                seq_ptr, num_heads_, num_kv_heads_, block_size_, scale_,
                window_left_, effective_splits_, q_stride_b_, q_stride_h_,
                k_stride_block_, k_stride_slot_, k_stride_head_,
                v_stride_block_, v_stride_slot_, v_stride_head_, bt_stride_b_);
        mars_flash_kvcache_detail::PagedDecodeCombineWaveKernel<__hpcc_bfloat16,
                                                                256>
            <<<grid_combine, kCThreads, 0, stream>>>(
                o_ptr, partial_acc, partial_m, partial_l, num_heads_,
                effective_splits_, o_stride_b_, o_stride_h_);
      } else {
        mars_flash_kvcache_detail::PagedDecodeSplitKvSubWave16Bf16Kernel<512>
            <<<grid_split, kWave, 0, stream>>>(
                partial_acc, partial_m, partial_l, q_ptr, k_ptr, v_ptr, bt_ptr,
                seq_ptr, num_heads_, num_kv_heads_, block_size_, scale_,
                window_left_, effective_splits_, q_stride_b_, q_stride_h_,
                k_stride_block_, k_stride_slot_, k_stride_head_,
                v_stride_block_, v_stride_slot_, v_stride_head_, bt_stride_b_);
        mars_flash_kvcache_detail::PagedDecodeCombineWaveKernel<__hpcc_bfloat16,
                                                                512>
            <<<grid_combine, kCThreads, 0, stream>>>(
                o_ptr, partial_acc, partial_m, partial_l, num_heads_,
                effective_splits_, o_stride_b_, o_stride_h_);
      }
      return;
    }

    const std::size_t vec_elems = static_cast<std::size_t>(head_dim_ / 64);
    const std::uintptr_t align_mask = vec_elems * 2 - 1;
    const bool aligned =
        ((reinterpret_cast<std::uintptr_t>(q.data()) & align_mask) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(k_cache.data()) & align_mask) ==
         0u) &&
        ((reinterpret_cast<std::uintptr_t>(v_cache.data()) & align_mask) ==
         0u) &&
        ((q_stride_b_ % vec_elems) == 0) && ((q_stride_h_ % vec_elems) == 0) &&
        ((k_stride_block_ % vec_elems) == 0) &&
        ((k_stride_slot_ % vec_elems) == 0) &&
        ((k_stride_head_ % vec_elems) == 0) &&
        ((v_stride_block_ % vec_elems) == 0) &&
        ((v_stride_slot_ % vec_elems) == 0) &&
        ((v_stride_head_ % vec_elems) == 0);

    DispatchFunc<ReducedFloatTypes, List<64, 128, 256, 512>, List<1, 2, 4>,
                 List<0, 1>>(
        {static_cast<int64_t>(q_dtype_), static_cast<int64_t>(head_dim_),
         static_cast<int64_t>(q_group_), static_cast<int64_t>(aligned ? 1 : 0)},
        [&](auto list_tag) {
          using TData = TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
          constexpr int kHeadDim = ListGet<1>(list_tag);
          constexpr int kQGroup = ListGet<2>(list_tag);
          constexpr bool kAligned = (ListGet<3>(list_tag) != 0);
          constexpr int kWave = mars_flash_kvcache_detail::kWaveSize;

          if constexpr (kHeadDim == 512 && kQGroup == 4) {
            return;
          } else {
            const auto* q_ptr = reinterpret_cast<const TData*>(q.data());
            const auto* k_ptr = reinterpret_cast<const TData*>(k_cache.data());
            const auto* v_ptr = reinterpret_cast<const TData*>(v_cache.data());
            const auto* bt_ptr =
                reinterpret_cast<const std::int32_t*>(block_table->data());
            const auto* seq_ptr =
                reinterpret_cast<const std::int32_t*>(cache_seqlens->data());
            auto* o_ptr = reinterpret_cast<TData*>(out.data());

            if (use_split) {
              const std::size_t n = batch_size_ *
                                    static_cast<std::size_t>(num_heads_) *
                                    static_cast<std::size_t>(effective_splits_);
              float* ws = static_cast<float*>(workspace_);
              float* partial_acc = ws;
              float* partial_m = partial_acc + n * kHeadDim;
              float* partial_l = partial_m + n;

              dim3 grid_split(static_cast<unsigned>(num_heads_ / kQGroup),
                              static_cast<unsigned>(batch_size_),
                              static_cast<unsigned>(effective_splits_));
              mars_flash_kvcache_detail::PagedDecodeSplitKvGqaKernel<
                  TData, kHeadDim, kQGroup, kAligned>
                  <<<grid_split, kWave, 0, stream>>>(
                      partial_acc, partial_m, partial_l, q_ptr, k_ptr, v_ptr,
                      bt_ptr, seq_ptr, num_heads_, num_kv_heads_, block_size_,
                      scale_, window_left_, effective_splits_, q_stride_b_,
                      q_stride_h_, k_stride_block_, k_stride_slot_,
                      k_stride_head_, v_stride_block_, v_stride_slot_,
                      v_stride_head_, bt_stride_b_);

              dim3 grid_combine(static_cast<unsigned>(num_heads_),
                                static_cast<unsigned>(batch_size_));
              mars_flash_kvcache_detail::PagedDecodeCombineWaveKernel<TData,
                                                                      kHeadDim>
                  <<<grid_combine,
                     kWave * mars_flash_kvcache_detail::kCombineWaves, 0,
                     stream>>>(o_ptr, partial_acc, partial_m, partial_l,
                               num_heads_, effective_splits_, o_stride_b_,
                               o_stride_h_);
            } else {
              dim3 grid(static_cast<unsigned>(num_heads_ / kQGroup),
                        static_cast<unsigned>(batch_size_));
              mars_flash_kvcache_detail::PagedDecodeSinglePassGqaKernel<
                  TData, kHeadDim, kQGroup, kAligned>
                  <<<grid, kWave, 0, stream>>>(
                      o_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, seq_ptr, num_heads_,
                      num_kv_heads_, block_size_, scale_, window_left_,
                      q_stride_b_, q_stride_h_, o_stride_b_, o_stride_h_,
                      k_stride_block_, k_stride_slot_, k_stride_head_,
                      v_stride_block_, v_stride_slot_, v_stride_head_,
                      bt_stride_b_);
            }
          }
        },
        "MarsFlashAttnWithKvcache::operator()");
  }

 private:
  template <typename Lengths>
  static Tensor checked_q(const Config& config,
                          INFINI_MARS_KVCACHE_PARAMS(Lengths)) {
    if (!supports(config, INFINI_MARS_KVCACHE_VALUES)) {
      throw std::invalid_argument(
          "Unsupported Mars native FlashAttnWithKvcache configuration");
    }
    return q;
  }

  int num_heads_{0};
  int num_kv_heads_{0};
  int head_dim_{0};
  int block_size_{0};
  int window_left_{-1};
  int q_group_{1};
  int effective_splits_{1};
  float scale_{1.0f};
  std::int64_t q_stride_b_{0};
  std::int64_t q_stride_h_{0};
  std::int64_t o_stride_b_{0};
  std::int64_t o_stride_h_{0};
  std::int64_t k_stride_block_{0};
  std::int64_t k_stride_slot_{0};
  std::int64_t k_stride_head_{0};
  std::int64_t v_stride_block_{0};
  std::int64_t v_stride_slot_{0};
  std::int64_t v_stride_head_{0};
  std::int64_t bt_stride_b_{0};
  std::size_t workspace_bytes_{0};
};

}  // namespace infini::ops

#undef INFINI_MARS_KVCACHE_PARAMS
#undef INFINI_MARS_KVCACHE_VALUES

#endif
