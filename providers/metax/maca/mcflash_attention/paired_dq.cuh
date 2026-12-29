#pragma once

// Included after ordered_dq.cuh in the provider's private namespace.
namespace ordered_dq {
// Each 16-byte vector carries two successive components of one 8-lane
// dot product for each of two successive keys. Thus components u and u+1
// are eight physical channels apart. No alignment assumption on the BF16
// inputs beyond the existing training contract.
__device__ __forceinline__ float4 pack2(Read a, int j, int end, int h, int d) {
  const bool first = j < end, second = j + 1 < end;
  return make_float4(first ? a.get(j, h, d) : 0.f,
                     second ? a.get(j + 1, h, d) : 0.f,
                     first ? a.get(j, h, d + lanes) : 0.f,
                     second ? a.get(j + 1, h, d + lanes) : 0.f);
}

template<int D>
__global__ void paired(Read q, Read k, Read v, const B *out, const B *grad,
                       const float *lse, B *dq, int n, int keys, int heads,
                       int group, float scale, bool causal) {
  static_assert(D == 64 || D == 128);
  constexpr int items = D / lanes, pairs = tile / 2, cols = items / 2;
  static_assert(tile % 2 == 0 && items % 2 == 0 && sizeof(float4) == 16);
  static_assert(pairs * cols * lanes % threads == 0);
  __shared__ float4 kt[pairs][cols][lanes], vt[pairs][cols][lanes];
  const int tid = threadIdx.x, lane = tid % lanes;
  // Put long causal blocks first in the linear grid. Correctness does not
  // depend on how the device schedules independent CTAs.
  const int block = causal ? (n - 1) / queries - int(blockIdx.y) : int(blockIdx.y);
  const int begin = block * queries, i = begin + tid / lanes;
  const int h = blockIdx.x, kv = h / group;
  const int base = (i * heads + h) * D + lane;
  const float norm = i < n ? lse[h * n + i] : 0.f;
  float x[items], g[items], acc[items] = {};
  float delta = 0.f;
#pragma unroll
  for (int u = 0; u < items; ++u) {
    const int d = lane + u * lanes;
    x[u] = i < n ? q.get(i, h, d) : 0.f;
    g[u] = i < n ? float(grad[base + u * lanes]) : 0.f;
    if (i < n) delta = fmaf(g[u], float(out[base + u * lanes]), delta);
  }
  delta = sum8(delta);
  const int stop = causal && begin + queries < keys ? begin + queries : keys;
  const int valid = i < n ? (causal ? i + 1 : keys) : 0;
  for (int start = 0; start < stop; start += tile) {
#pragma unroll
    for (int p = tid; p < pairs * cols * lanes; p += threads) {
      const int r = p / (cols * lanes), c = p / lanes % cols;
      const int j = start + 2 * r, d = 2 * c * lanes + lane;
      kt[r][c][lane] = pack2(k, j, stop, kv, d);
      vt[r][c][lane] = pack2(v, j, stop, kv, d);
    }
    __syncthreads();
    // Interleave four independent FMA chains. Keep one pair of keys in
    // registers through both dot products and the ordered update. No
    // cross-key reduction, even on a fully visible tile.
#pragma unroll 1
    for (int r = 0; r < pairs; ++r) {
      float4 key[cols];
      float s0 = 0.f, s1 = 0.f, p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        const int u = 2 * c;
        const float4 a = kt[r][c][lane], b = vt[r][c][lane];
        key[c] = a;
        s0 = fmaf(x[u], a.x, s0);
        s1 = fmaf(x[u], a.y, s1);
        p0 = fmaf(g[u], b.x, p0);
        p1 = fmaf(g[u], b.y, p1);
        s0 = fmaf(x[u + 1], a.z, s0);
        s1 = fmaf(x[u + 1], a.w, s1);
        p0 = fmaf(g[u + 1], b.z, p0);
        p1 = fmaf(g[u + 1], b.w, p1);
      }
      // Every lane reaches all four exchanges, including a final odd key.
#pragma unroll
      for (int mask = lanes / 2; mask; mask /= 2) {
        s0 += __shfl_xor_sync(~0ULL, s0, mask, lanes);
        s1 += __shfl_xor_sync(~0ULL, s1, mask, lanes);
        p0 += __shfl_xor_sync(~0ULL, p0, mask, lanes);
        p1 += __shfl_xor_sync(~0ULL, p1, mask, lanes);
      }
      const int j = start + 2 * r;
      if (j < valid) {
        const float ds0 = expf(s0 * scale - norm) * (p0 - delta);
        if (j + 1 < valid) {
          const float ds1 = expf(s1 * scale - norm) * (p1 - delta);
#pragma unroll
          for (int c = 0; c < cols; ++c) {
            const int u = 2 * c;
            acc[u] = fmaf(ds1, key[c].y, fmaf(ds0, key[c].x, acc[u]));
            acc[u + 1] = fmaf(ds1, key[c].w, fmaf(ds0, key[c].z, acc[u + 1]));
          }
        } else {
          // Skip the masked FMA entirely. Multiplying by zero would leak
          // a nonfinite future key and could change signed zero.
#pragma unroll
          for (int c = 0; c < cols; ++c) {
            acc[2 * c] = fmaf(ds0, key[c].x, acc[2 * c]);
            acc[2 * c + 1] = fmaf(ds0, key[c].z, acc[2 * c + 1]);
          }
        }
      }
    }
    __syncthreads();
  }
  if (i < n) {
#pragma unroll
    for (int u = 0; u < items; ++u)
      dq[base + u * lanes] = B(acc[u] * scale);
  }
}

template<int D>
void submit_paired(const Backward::Args &a, float scale, bool causal, mcStream_t stream) {
  const int n = int(a.q.size(0)), heads = int(a.q.size(1));
  const auto read = [](const infini::ops::Tensor &t) {
    return Read{static_cast<const B *>(t.data()), int(t.stride(0)), int(t.stride(1))};
  };
  paired<D><<<dim3(heads, (n + queries - 1) / queries), threads, 0, stream>>>(
      read(a.q), read(a.k), read(a.v), static_cast<const B *>(a.out.data()),
      static_cast<const B *>(a.grad_out.data()), static_cast<const float *>(a.softmax_lse.data()),
      static_cast<B *>(const_cast<void *>(a.dq.data())), n, int(a.k.size(0)), heads,
      heads / int(a.k.size(1)), scale, causal);
}
} // namespace ordered_dq
