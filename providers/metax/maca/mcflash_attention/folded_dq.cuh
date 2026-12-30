#pragma once

// Included after ordered_dq.cuh. Lane l now owns both original partials
// l and l+4. The first butterfly becomes a local add. Do not reassociate
// the two stride-8 dot products into a single stride-4 FMA chain.
namespace ordered_dq {
constexpr int folded_lanes = lanes / 2;
constexpr int folded_threads = queries * folded_lanes;

__device__ __forceinline__ float fold4(float lo, float hi) {
  float x = lo + hi;
#pragma unroll
  for (int mask = folded_lanes / 2; mask; mask /= 2)
    x += __shfl_xor_sync(~0ULL, x, mask, folded_lanes);
  return x;
}

// One vector holds channels d,d+4,d+8,d+12 of one key. Scalar BF16
// source accesses keep the existing layout and alignment requirements.
__device__ __forceinline__ float4 pack_folded(Read a, int j, int h, int d) {
  return make_float4(a.get(j,h,d), a.get(j,h,d+folded_lanes),
                     a.get(j,h,d+lanes), a.get(j,h,d+lanes+folded_lanes));
}

template<int D>
__global__ void folded(Read q, Read k, Read v, const B *out, const B *grad,
                       const float *lse, B *dq, int n, int keys, int heads,
                       int group, float scale, bool causal) {
  static_assert((D == 64 || D == 128) && lanes == 8 && sizeof(float4) == 16);
  constexpr int cols = D / (4 * folded_lanes), items = 4 * cols;
  constexpr int width = cols * folded_lanes;
  static_assert(tile * width % folded_threads == 0);
  __shared__ float4 kt[tile][width], vt[tile][width];
  const int tid = threadIdx.x, lane = tid % folded_lanes;
  const int block = causal ? (n - 1) / queries - int(blockIdx.y) : int(blockIdx.y);
  const int begin = block * queries, i = begin + tid / folded_lanes;
  const int h = blockIdx.x, kv = h / group;
  const int base = (i * heads + h) * D + lane;
  const float norm = i < n ? lse[h * n + i] : 0.f;
  float x[items], g[items], acc[items] = {};
  float dl = 0.f, dh = 0.f;
#pragma unroll
  for (int u = 0; u < items; u += 2) {
    const int off = u * folded_lanes;
    x[u] = i < n ? q.get(i, h, lane + off) : 0.f;
    x[u+1] = i < n ? q.get(i, h, lane + off + folded_lanes) : 0.f;
    g[u] = i < n ? float(grad[base + off]) : 0.f;
    g[u+1] = i < n ? float(grad[base + off + folded_lanes]) : 0.f;
    if (i < n) {
      dl = fmaf(g[u], float(out[base + off]), dl);
      dh = fmaf(g[u+1], float(out[base + off + folded_lanes]), dh);
    }
  }
  const float delta = fold4(dl, dh);
  const int stop = causal && begin + queries < keys ? begin + queries : keys;
  const int valid = i < n ? (causal ? i + 1 : keys) : 0;
  for (int start = 0; start < stop; start += tile) {
#pragma unroll
    for (int p = tid; p < tile * width; p += folded_threads) {
      const int r = p / width, c = p % width, j = start + r;
      const int d = (c / folded_lanes) * (4 * folded_lanes) + lane;
      kt[r][c] = j < stop ? pack_folded(k,j,kv,d) : make_float4(0.f,0.f,0.f,0.f);
      vt[r][c] = j < stop ? pack_folded(v,j,kv,d) : make_float4(0.f,0.f,0.f,0.f);
    }
    __syncthreads();
    // Keep a single key in registers. Four independent FMA chains
    // provide instruction-level parallelism without pairing two D128 keys.
#pragma unroll 1
    for (int r = 0; r < tile; ++r) {
      float4 key[cols];
      float sl = 0.f, sh = 0.f, pl = 0.f, ph = 0.f;
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        const int u = 4 * c, col = c * folded_lanes + lane;
        const float4 a = kt[r][col], b = vt[r][col];
        key[c] = a;
        sl = fmaf(x[u],   a.x, sl);
        sh = fmaf(x[u+1], a.y, sh);
        pl = fmaf(g[u],   b.x, pl);
        ph = fmaf(g[u+1], b.y, ph);
        sl = fmaf(x[u+2], a.z, sl);
        sh = fmaf(x[u+3], a.w, sh);
        pl = fmaf(g[u+2], b.z, pl);
        ph = fmaf(g[u+3], b.w, ph);
      }
      const float score = fold4(sl, sh);
      const float dp = fold4(pl, ph);
      // Tail lanes take part in the shuffles. Skip the update entirely
      // for masked keys, including NaNs, and preserve increasing j.
      if (start + r < valid) {
        const float ds = expf(score * scale - norm) * (dp - delta);
#pragma unroll
        for (int c = 0; c < cols; ++c) {
          acc[4*c]   = fmaf(ds, key[c].x, acc[4*c]);
          acc[4*c+1] = fmaf(ds, key[c].y, acc[4*c+1]);
          acc[4*c+2] = fmaf(ds, key[c].z, acc[4*c+2]);
          acc[4*c+3] = fmaf(ds, key[c].w, acc[4*c+3]);
        }
      }
    }
    __syncthreads();
  }
  if (i < n) {
#pragma unroll
    for (int u = 0; u < items; ++u)
      dq[base + u * folded_lanes] = B(acc[u] * scale);
  }
}

template<int D>
void submit_folded(const Backward::Args &a, float scale, bool causal, mcStream_t stream) {
  const int n = int(a.q.size(0)), heads = int(a.q.size(1));
  const auto read = [](const infini::ops::Tensor &t) {
    return Read{static_cast<const B *>(t.data()), int(t.stride(0)), int(t.stride(1))};
  };
  folded<D><<<dim3(heads, (n + queries - 1) / queries), folded_threads, 0, stream>>>(
      read(a.q), read(a.k), read(a.v), static_cast<const B *>(a.out.data()),
      static_cast<const B *>(a.grad_out.data()), static_cast<const float *>(a.softmax_lse.data()),
      static_cast<B *>(const_cast<void *>(a.dq.data())), n, int(a.k.size(0)), heads,
      heads / int(a.k.size(1)), scale, causal);
}
} // namespace ordered_dq
