#pragma once

// Included in attention.cc's private namespace. One CTA owns 32 query
// rows of one head. No inter-CTA contribution to an output element.
namespace ordered_dq {
using B = __maca_bfloat16;
constexpr int lanes = 8, queries = 32, tile = 16;
constexpr int threads = queries * lanes;

struct Read {
  const B *data;
  int token, head;
  __device__ __forceinline__ float get(int t, int h, int d) const {
    return float(data[t * token + h * head + d]);
  }
};

__device__ __forceinline__ float sum8(float x) {
#pragma unroll
  for (int mask = lanes / 2; mask; mask /= 2)
    x += __shfl_xor_sync(~0ULL, x, mask, lanes);
  return x;
}

// P_ij = exp(scale * Q_i.K_j - LSE_i)
// dQ_i = scale * sum_j P_ij * (dO_i.V_j - dO_i.O_i) * K_j.
// Like the packed VJP, consume the saved output and LSE. Do not read
// the vendor's dQ, internal accumulators or descriptor lifetimes.
template<int D>
__global__ void recompute(Read q, Read k, Read v, const B *out, const B *grad,
                          const float *lse, B *dq, int n, int keys, int heads,
                          int group, float scale, bool causal) {
  static_assert(D == 64 || D == 128);
  constexpr int items = D / lanes;
  __shared__ float kt[tile][D], vt[tile][D];
  const int tid = threadIdx.x, lane = tid % lanes;
  const int begin = blockIdx.x * queries;
  const int i = begin + tid / lanes, h = blockIdx.y, kv = h / group;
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
  // Rectangular causal calls are excluded by trainable(). This upper
  // bound is uniform, including the last incomplete query tile.
  const int stop = causal && begin + queries < keys ? begin + queries : keys;
  for (int start = 0; start < stop; start += tile) {
#pragma unroll
    for (int p = tid; p < tile * D; p += threads) {
      const int r = p / D, d = p % D, j = start + r;
      kt[r][d] = j < stop ? k.get(j, kv, d) : 0.f;
      vt[r][d] = j < stop ? v.get(j, kv, d) : 0.f;
    }
    __syncthreads();
#pragma unroll 2
    for (int r = 0; r < tile; ++r) {
      const int j = start + r;
      float score = 0.f, dp = 0.f;
#pragma unroll
      for (int u = 0; u < items; ++u) {
        const int d = lane + u * lanes;
        score = fmaf(x[u], kt[r][d], score);
        dp = fmaf(g[u], vt[r][d], dp);
      }
      // Tail lanes still take part in both wave exchanges.
      score = sum8(score);
      dp = sum8(dp);
      if (i < n && j < stop && (!causal || j <= i)) {
        const float ds = expf(score * scale - norm) * (dp - delta);
#pragma unroll
        for (int u = 0; u < items; ++u)
          acc[u] = fmaf(ds, kt[r][lane + u * lanes], acc[u]);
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
void submit(const Backward::Args &a, float scale, bool causal, mcStream_t stream) {
  const int n = int(a.q.size(0)), heads = int(a.q.size(1));
  const auto read = [](const infini::ops::Tensor &x) {
    return Read{static_cast<const B *>(x.data()), int(x.stride(0)), int(x.stride(1))};
  };
  recompute<D><<<dim3((n + queries - 1) / queries, heads), threads, 0, stream>>>(
      read(a.q), read(a.k), read(a.v), static_cast<const B *>(a.out.data()),
      static_cast<const B *>(a.grad_out.data()), static_cast<const float *>(a.softmax_lse.data()),
      static_cast<B *>(const_cast<void *>(a.dq.data())), n, int(a.k.size(0)), heads,
      heads / int(a.k.size(1)), scale, causal);
}
} // namespace ordered_dq
