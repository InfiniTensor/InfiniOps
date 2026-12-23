// SPDX-License-Identifier: Apache-2.0
// Sorting adapted from vLLM's moe_align_sum_kernels.cu.
// Copyright contributors to the vLLM project.
#include <musa_bf16.h>
#include <sqmma.h>

#include "sqmma.h"

namespace infini::ops {

namespace moore_fp8_moe_sqmma_detail {

// Expert-local order is private; projections write original route slots.
__global__ void CountAndPrefix(const int32_t* ids, size_t routes,
                               int32_t* sorted, size_t rows, int32_t* experts,
                               int32_t* total, int num_experts) {
  // Keep the histogram and scatter cursors within one CTA for small batches.
  __shared__ int counts[256];
  __shared__ int next;
  const int tid = threadIdx.x;
  if (tid == 0) next = 0;
  counts[tid] = 0;
  const int pad = static_cast<int>(routes);
  for (size_t i = tid; i < rows / 4; i += blockDim.x)
    reinterpret_cast<int4*>(sorted)[i] = make_int4(pad, pad, pad, pad);
  __syncthreads();
  for (size_t i = tid; i < routes; i += blockDim.x)
    atomicAdd(counts + ids[i], 1);
  __syncthreads();

  // Only active experts reserve tiles. Their order is private to RoutedSqmma.
  if (tid < num_experts && counts[tid]) {
    const int padded = (counts[tid] + 15) / 16 * 16;
    const int offset = atomicAdd(&next, padded);
    counts[tid] = offset;
    for (int i = offset; i < offset + padded; i += 16) experts[i / 16] = tid;
  }
  __syncthreads();
  if (tid == 0) *total = next;
  for (size_t i = tid; i < routes; i += blockDim.x)
    sorted[atomicAdd(counts + ids[i], 1)] = i;
}

template <bool Split, bool Direct = false>
__device__ __forceinline__ void ComputeTile(
    const uint8_t* a, const uint8_t* w, const float* as, const float* ws,
    const int32_t* sorted, const int32_t* experts, const int32_t* total,
    __mt_bfloat16* out, int n, int k, int routes, int topk, int shared_rows,
    const uint8_t* shared_w, const float* shared_ws, int shared_offset,
    float* products) {
  constexpr int parts = Split ? 8 : 1;
  const int tile_m = blockIdx.x / (n / 64) / parts, pn = blockIdx.x % (n / 64);
  const int part = blockIdx.x / (n / 64) % parts;
  const int pm = tile_m - (shared_rows + 15) / 16;
  if constexpr (!Direct) {
    if (pm >= 0 && pm * 16 >= *total) return;
  }
  const int tid = threadIdx.x, expert = pm < 0 ? 0 : experts[pm];
  int local = routes;
  if constexpr (Direct) {
    // All 24 routes fit in one ballot. Elect a tile leader for each group
    // of 16 occurrences, including repeated IDs within the same token.
    if (pm >= 0) {
      const int lane = tid % 32;
      const int id = lane < routes ? experts[lane] : -1;
      unsigned mask = __ballot_sync(0xffffffffu, id == expert);
      const unsigned prior = mask & ((1u << pm) - 1);
      if (__popc(prior) % 16) return;
      mask &= ~prior;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (tid / 8 == i && mask) local = __ffs(mask) - 1;
        mask &= mask - 1;
      }
    }
  }
  // Shared tiles read consecutive rows and follow the routed output.
  if (pm < 0) {
    a += shared_offset * k;
    if constexpr (!Split) as += shared_offset * (k / 128);
    w = shared_w;
    ws = shared_ws;
    if constexpr (Split)
      products += routes * n * 32;
    else
      out += routes * n;
    routes = shared_rows;
    topk = 1;
  }
  __shared__ __align__(256) uint8_t sa[16][128];
  __shared__ __align__(256) uint8_t sb[64][128];
  const int row = (tid / 8) % 4 + (tid / 32) * 4;
  const int route =
      pm < 0 ? tile_m * 16 + row : (Direct ? local : sorted[pm * 16 + row]);
  const int input = route / topk;
  float accumulator[8] = {};
  namespace sqm = mtmusa::sqmma;
  sqm::sqmmadesc<sqm::desc_a, __mt_fp8_e4m3> da;
  sqm::sqmmadesc<sqm::desc_b, __mt_fp8_e4m3> db;
  // MP31 descriptor: shared address [0,18), leading stride [18,21), SG [21,23).
  constexpr uint32_t descriptor_flags = (5u << 18) | (1u << 21);  // 128B, SG16.
  da.desc_ =
      (__cvta_generic_to_shared(&sa[0][0]) & 0x3ffffu) | descriptor_flags;
  db.desc_ =
      (__cvta_generic_to_shared(&sb[0][0]) & 0x3ffffu) | descriptor_flags;
  using Shared = __attribute__((address_space(3))) void*;

  using Global = __attribute__((address_space(1))) const void*;
  const int ar = tid / 8, ac = tid % 8 * 16;
  const int aid =
      pm < 0 ? tile_m * 16 + ar : (Direct ? local : sorted[pm * 16 + ar]);
  const auto* tile =
      w + (static_cast<size_t>(expert) * n + pn * 64 + ar) * k + ac;
  const int groups = k / 128 / parts;
  for (int kb = part * groups; kb < (part + 1) * groups; ++kb) {
    // Stage weights while loading the routed activation and block scales.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto ba = __cvta_generic_to_shared(&sb[ar + j * 16][ac]);
      const auto* src = tile + j * 16 * k + kb * 128;
      __musa_memcpy_g2s(
          (Shared)__cvta_shared_to_generic(ba ^ ((ba >> 4) & 0xf0)),
          (Global)src, 16, 128);
    }
    const float scale =
        !Split && route < routes
            ? as[input * (k / 128) + kb] *
                  ws[(expert * (n / 128) + pn / 2) * (k / 128) + kb]
            : 0.f;
    const auto av =
        aid < routes
            ? *reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(aid / topk) * k + kb * 128 + ac)
            : uint4{0, 0, 0, 0};
    const auto aa = __cvta_generic_to_shared(&sa[ar][ac]);
    *static_cast<uint4*>(__cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0))) =
        av;
    __musa_memcpy_g2s_wait();
    __syncthreads();
    sqm::fragment<sqm::accumulator, 16, 64, 128, float> dot{};
    sqm::mma_sync(dot, da, db, dot, sqm::mem_row_major, sqm::mem_col_major,
                  sqm::positive, sqm::positive, sqm::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    if constexpr (Split) {
      if (route < routes) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = tid % 8 + (j % 2) * 8 + (j / 2) * 16;
          products[(route * 32 + kb) * 512 + pn * 64 + col] = dot.x[j];
        }
      }
    } else
#pragma unroll
      for (int j = 0; j < 8; ++j) accumulator[j] += dot.x[j] * scale;
    __syncthreads();
  }
  if (!Split && route < routes) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = tid % 8 + (j % 2) * 8 + (j / 2) * 16;
      out[static_cast<size_t>(route) * n + pn * 64 + col] =
          __float2bfloat16(accumulator[j]);
    }
  }
}

__global__ void RoutedSqmma(const uint8_t* a, const uint8_t* w, const float* as,
                            const float* ws, const int32_t* sorted,
                            const int32_t* experts, const int32_t* total,
                            __mt_bfloat16* out, int n, int k, int routes,
                            int topk, int shared_rows, const uint8_t* shared_w,
                            const float* shared_ws, int shared_offset) {
  ComputeTile<false>(a, w, as, ws, sorted, experts, total, out, n, k, routes,
                     topk, shared_rows, shared_w, shared_ws, shared_offset,
                     nullptr);
}

// Four rows and six routes leave too few independent 64-column tiles.
// Generate each 128-wide dot separately and preserve the original FP32
// accumulation order across all 32 groups, including the shared expert.
__global__ void DirectGateProducts(const uint8_t* a, const uint8_t* w,
                                   const int32_t* ids, const uint8_t* shared_w,
                                   float* products) {
  ComputeTile<true, true>(a, w, nullptr, nullptr, nullptr, ids, nullptr,
                          nullptr, 512, 4096, 24, 6, 4, shared_w, nullptr, 0,
                          products);
}
__global__ void DirectDown(const uint8_t* a, const uint8_t* w, const float* as,
                           const float* ws, const int32_t* ids,
                           const uint8_t* shared_w, const float* shared_ws,
                           __mt_bfloat16* out) {
  ComputeTile<false, true>(a, w, as, ws, nullptr, ids, nullptr, out, 4096, 256,
                           24, 1, 4, shared_w, shared_ws, 24, nullptr);
}

}  // namespace moore_fp8_moe_sqmma_detail

Operator<Fp8MoeGemv, Device::Type::kMoore, 1>::Operator(
    const Tensor a, const Tensor b, const Tensor a_scale, const Tensor b_scale,
    const Tensor ids, Tensor out)
    : Fp8MoeGemv(a, b, a_scale, b_scale, ids, out),
      rows_((std::min(ids.numel() + b.size(0) * 15, ids.numel() * 16) + 15) /
            16 * 16) {
  assert(b.size(0) <= 256);
  // Allocate at Make; graph owners retain this operator and its scratch.
  sorted_ = reinterpret_cast<int32_t*>(
      buffer_.Allocate((rows_ + rows_ / 16 + 1) * sizeof(int32_t)));
  experts_ = sorted_ + rows_;
  total_ = experts_ + rows_ / 16;
}

}  // namespace infini::ops
