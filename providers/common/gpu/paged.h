#pragma once
#include "logical.h"
namespace {
struct Paging {
  View table, lengths, q_prefix;
  Size row = 0, length = 0;
  int page[256]{};
};
// Each block reduces one query/key score, then updates an independent
// 128-column tile of the online softmax. No score matrix or scratch copy.
__global__ void attend_pages(Floating q, Floating k, Floating v, Floating y,
                             Paging p, Size heads, float scale, Size tasks) {
  __shared__ float part[128];
  const Size dk = k.sizes[3], dv = v.sizes[3], tiles = (dv + 127) / 128;
  const Size t = threadIdx.x;
  for (Size task = blockIdx.x; task < tasks; task += gridDim.x) {
    const Size col = (task % tiles) * 128 + t, head = task / tiles + p.row * heads;
    const Size kv = head % heads / (heads / k.sizes[2]);
    Size batch = head / heads, length = p.length;
    if (p.q_prefix.ptr) {
      batch = 0;
      while (batch < p.table.sizes[0] && Size(p.q_prefix.at<int>(batch+1)) <= head / heads) ++batch;
      if (batch == p.table.sizes[0]) continue;
      const int keys = p.lengths.at<int>(batch+1) - p.lengths.at<int>(batch);
      const int after = p.q_prefix.at<int>(batch+1) - 1 - int(head / heads);
      length = keys > after ? Size(keys - after) : 0;
    } else if (p.lengths.ptr) length = p.lengths.at<int>(batch);
    float peak = -INFINITY, denom = 0, sum = 0;
    for (Size j = 0; j < length; ++j) {
      const Size slot = j / k.sizes[1];
      const Size page = p.table.ptr ? p.table.at<int>(batch * p.table.sizes[1] + slot) : p.page[slot];
      const Size src = (page * k.sizes[1] + j % k.sizes[1]) * k.sizes[2] + kv;
      float dot = 0;
      for (Size d = t; d < dk; d += 128)
        dot += q.read(head * dk + d) * k.read(src * dk + d);
      part[t] = dot;
      __syncthreads();
      for (int step = 64; step; step >>= 1) {
        if (t < step) part[t] += part[t + step];
        __syncthreads();
      }
      const float score = part[0] * scale;
      __syncthreads();
      const float next = fmaxf(peak, score), old = expf(peak-next), w = expf(score-next);
      denom = denom * old + w;
      if (col < dv) sum = sum * old + w * v.read(src * dv + col);
      peak = next;
    }
    if (col < dv) y.write(head * dv + col, denom ? sum / denom : 0);
  }
}
inline void submit_paged(const Context &ctx, const Tensor &q, const Tensor &k, const Tensor &v,
                         const Tensor &y, const Paging &p, double scale) {
  const Size heads = q.size(-2);
  const Size tasks = (p.table.ptr ? q.size(0) : 1) * heads * ((v.size(3) + 127) / 128);
  if (!tasks) return;
  attend_pages<<<std::min<Size>(65535,tasks),128,0,static_cast<Stream>(ctx.stream)>>>(
      Floating(q), Floating(k), Floating(v), Floating(y), p, heads, float(scale), tasks);
  check_launch();
}
} // namespace
