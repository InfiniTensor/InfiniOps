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

__global__ void RoutedSqmma(const uint8_t* a, const uint8_t* w, const float* as,
                            const float* ws, const int32_t* sorted,
                            const int32_t* experts, const int32_t* total,
                            __mt_bfloat16* out, int n, int k, int routes,
                            int topk) {
  const int pm = blockIdx.x / (n / 64), pn = blockIdx.x % (n / 64);
  if (pm * 16 >= *total) return;
  const int tid = threadIdx.x, expert = experts[pm];
  __shared__ __align__(256) uint8_t sa[16][128];
  __shared__ __align__(256) uint8_t sb[64][128];
  const int row = (tid / 8) % 4 + (tid / 32) * 4;
  const int route = sorted[pm * 16 + row];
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
  for (int kb = 0; kb < k / 128; ++kb) {
    const int ar = tid / 8, ac = tid % 8 * 16;
    const int aid = sorted[pm * 16 + ar];
    const auto av =
        aid < routes
            ? *reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(aid / topk) * k + kb * 128 + ac)
            : uint4{0, 0, 0, 0};
    const auto aa = __cvta_generic_to_shared(&sa[ar][ac]);
    *static_cast<uint4*>(__cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0))) =
        av;
    for (int j = tid; j < 512; j += 128) {
      const int br = j / 8, bc = j % 8 * 16;
      const auto ba = __cvta_generic_to_shared(&sb[br][bc]);
      *static_cast<uint4*>(__cvta_shared_to_generic(ba ^ ((ba >> 4) & 0xf0))) =
          *reinterpret_cast<const uint4*>(
              w + (static_cast<size_t>(expert) * n + pn * 64 + br) * k +
              kb * 128 + bc);
    }
    __syncthreads();
    sqm::fragment<sqm::accumulator, 16, 64, 128, float> dot{};
    sqm::mma_sync(dot, da, db, dot, sqm::mem_row_major, sqm::mem_col_major,
                  sqm::positive, sqm::positive, sqm::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    const float scale =
        route < routes ? as[input * (k / 128) + kb] *
                             ws[(expert * (n / 128) + pn / 2) * (k / 128) + kb]
                       : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) accumulator[j] += dot.x[j] * scale;
    __syncthreads();
  }
  if (route < routes) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = tid % 8 + (j % 2) * 8 + (j / 2) * 16;
      out[static_cast<size_t>(route) * n + pn * 64 + col] =
          __float2bfloat16(accumulator[j]);
    }
  }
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
