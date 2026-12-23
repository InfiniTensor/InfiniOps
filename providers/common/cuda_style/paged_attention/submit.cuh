#pragma once
#include "plan.h"

// Adapted from InfiniTensor/InfiniOps 4d32ac4 native/cuda/ops/
// reshape_and_cache_flash/kernel.cuh and flash_mla_warp.cuh.
// Preserve per-lane dot order, online softmax and final rounding. Prefill
// and decode share the same reduction with independent row strides.
namespace infini::ops::cuda_style::paged {
template <typename Tdata, int kBlockSize>
__global__ void ReshapeAndCacheFlashKernel(
    Tdata* __restrict__ k_cache, Tdata* __restrict__ v_cache,
    const Tdata* __restrict__ k, const Tdata* __restrict__ v,
    const int64_t* __restrict__ slot_mapping, std::size_t head_size,
    std::size_t v_head_size, std::size_t capacity, std::size_t cache_block_size,
    std::ptrdiff_t k_src_stride, std::ptrdiff_t v_src_stride,
    std::ptrdiff_t k_src_head_stride, std::ptrdiff_t v_src_head_stride,
    std::ptrdiff_t k_cache_block_stride, std::ptrdiff_t v_cache_block_stride,
    std::ptrdiff_t k_cache_head_stride, std::ptrdiff_t v_cache_head_stride,
    std::ptrdiff_t k_cache_slot_stride, std::ptrdiff_t v_cache_slot_stride) {
  auto head_idx = static_cast<std::size_t>(blockIdx.x);
  auto token_idx = static_cast<std::size_t>(blockIdx.y);
  int64_t slot = slot_mapping[token_idx];

  if (slot < 0 || std::size_t(slot) >= capacity) {
    return;
  }

  auto physical_block_idx = static_cast<std::size_t>(slot) / cache_block_size;
  auto block_offset = static_cast<std::size_t>(slot) % cache_block_size;

  const Tdata* k_src =
      k + token_idx * k_src_stride + head_idx * k_src_head_stride;
  const Tdata* v_src =
      v + token_idx * v_src_stride + head_idx * v_src_head_stride;
  Tdata* k_dst = k_cache + physical_block_idx * k_cache_block_stride +
                 head_idx * k_cache_head_stride +
                 block_offset * k_cache_slot_stride;
  Tdata* v_dst = v_cache + physical_block_idx * v_cache_block_stride +
                 head_idx * v_cache_head_stride +
                 block_offset * v_cache_slot_stride;

  for (std::size_t i = threadIdx.x; i < head_size; i += kBlockSize) {
    k_dst[i] = k_src[i];
  }
  for (std::size_t i = threadIdx.x; i < v_head_size; i += kBlockSize) {
    v_dst[i] = v_src[i];
  }
}

template<class T, class Stream>
void launch_write(const Write::Args &a, Stream stream) {
  constexpr int threads = 256;
  const auto &k = a.key, &v = a.value, &kc = a.key_cache, &vc = a.value_cache;
  const dim3 grid(static_cast<unsigned>(k.size(1)), static_cast<unsigned>(a.slot_mapping.size(0)));
  ReshapeAndCacheFlashKernel<T, threads><<<grid, threads, 0, stream>>>(
      static_cast<T *>(const_cast<void *>(kc.data())), static_cast<T *>(const_cast<void *>(vc.data())),
      static_cast<const T *>(k.data()), static_cast<const T *>(v.data()),
      static_cast<const int64_t *>(a.slot_mapping.data()), k.size(2), v.size(2),
      kc.size(0) * kc.size(1), kc.size(1), k.stride(0), v.stride(0), k.stride(1), v.stride(1),
      kc.stride(0), vc.stride(0), kc.stride(2), vc.stride(2), kc.stride(1), vc.stride(1));
}

template<class T, class Shuffle, int Capacity>
__global__ void paged_warp(Layout g, Inputs x) {
  const int row = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
  int seq = row;
  if (x.prefix) {
    int lo = 0, hi = g.batch;
    while (lo + 1 < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (x.prefix[mid] <= row) lo = mid;
      else hi = mid;
    }
    seq = lo;
  }
  const auto count = x.prefix
      ? std::int64_t(x.lengths[seq + 1]) - x.lengths[seq] - (std::int64_t(x.prefix[seq + 1]) - row) + 1
      : std::int64_t(x.lengths[seq]);
  const int visible = count > 0 && count <= g.pages * g.block ? int(count) : 0;
  const int kv = head / (g.heads / g.kv_heads);
  const int qn = g.dk / lanes, vn = g.dv / lanes;
  const T *q = static_cast<const T *>(x.q) + row * g.q_row + head * g.q_head + lane * qn;
  T *out = static_cast<T *>(x.out) + row * g.out_row + head * g.out_head + lane * vn;
  const int *table = x.table + seq * g.table_row;
  const float scale_log2 = g.scale * 1.4426950408889634f;
  float query[Capacity], acc[Capacity] = {};
#pragma unroll
  for (int i = 0; i < Capacity; ++i)
    if (i < qn) query[i] = static_cast<float>(q[i]);
  float m = -INFINITY, l = 0;
  for (int page = 0, start = 0; start < visible; ++page) {
    const int physical = table[page];
    // Table contents are a caller precondition. Never form an out-of-bounds
    // device pointer even when a live table contains an invalid page.
    if (physical < 0 || physical >= g.physical) return;
    const T *k = static_cast<const T *>(x.k) + physical * g.k_block + kv * g.k_head + lane * qn;
    const T *v = static_cast<const T *>(x.v) + physical * g.v_block + kv * g.v_head + lane * vn;
    const int end = min(g.block, visible - start);
    for (int t = 0; t < end; ++t) {
      float dot = 0;
#pragma unroll
      for (int i = 0; i < Capacity; ++i)
        if (i < qn) dot += query[i] * static_cast<float>(k[t * g.k_row + i]);
      for (int offset = lanes / 2; offset > 0; offset /= 2)
        dot += Shuffle::down(dot, offset);
      float alpha = 1, beta = 0;
      if (!lane) {
        const float score = dot * scale_log2;
        const float next = fmaxf(m, score);
        alpha = exp2f(m - next);
        beta = exp2f(score - next);
        l = l * alpha + beta;
        m = next;
      }
      alpha = Shuffle::first(alpha);
      beta = Shuffle::first(beta);
#pragma unroll
      for (int i = 0; i < Capacity; ++i)
        if (i < vn) acc[i] = acc[i] * alpha + beta * static_cast<float>(v[t * g.v_row + i]);
    }
    start += end;
  }
  const float inv_l = Shuffle::first(1.0f / (l + 1e-6f));
#pragma unroll
  for (int i = 0; i < Capacity; ++i)
    if (i < vn) out[i] = static_cast<T>(acc[i] * inv_l);
}

template<class T, class Shuffle, class Stream>
void launch(const Layout &g, Inputs x, Stream stream) {
  const dim3 grid(g.heads, g.rows);
  const int width = std::max(g.dk, g.dv);
  if (width <= 4 * lanes)
    paged_warp<T, Shuffle, 4><<<grid, lanes, 0, stream>>>(g, x);
  else if (width <= 8 * lanes)
    paged_warp<T, Shuffle, 8><<<grid, lanes, 0, stream>>>(g, x);
  else if (width <= 16 * lanes)
    paged_warp<T, Shuffle, 16><<<grid, lanes, 0, stream>>>(g, x);
  else
    paged_warp<T, Shuffle, max_per_lane><<<grid, lanes, 0, stream>>>(g, x);
}

template<class Backend>
void submit(const Context &ctx, const Layout &layout, Inputs x, DataType type) {
  Backend::check_launch();
  auto stream = static_cast<typename Backend::Stream>(ctx.stream);
  if (type == DataType::kFloat16) launch<typename Backend::Half, Backend>(layout, x, stream);
  else launch<typename Backend::BFloat16, Backend>(layout, x, stream);
  Backend::check_launch();
}

template<class Backend>
void submit_write(const Context &ctx, const Write::Args &a) {
  Backend::check_launch();
  auto stream = static_cast<typename Backend::Stream>(ctx.stream);
  if (a.key.dtype() == DataType::kFloat16) launch_write<typename Backend::Half>(a, stream);
  else if (a.key.dtype() == DataType::kFloat32) launch_write<float>(a, stream);
  else launch_write<typename Backend::BFloat16>(a, stream);
  Backend::check_launch();
}
} // namespace infini::ops::cuda_style::paged
