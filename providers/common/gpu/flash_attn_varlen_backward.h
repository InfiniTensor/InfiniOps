#pragma once
#include "logical.h"
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
namespace {
struct GradData {
  Floating q, k, v, out, grad, lse;
  View qs, ks;
  long long left, right;
  float scale;
  bool causal;
};
// A block owns all channels of one query head or one KV head, so grouped
// gradients are reduced in FP32 before the sole write to narrow storage.
template<bool Query> __global__ void backward(GradData a, Floating dest, Floating dv) {
  const Size width = a.q.sizes[2], heads = a.q.sizes[1], groups = a.k.sizes[1], ratio = heads / groups;
  const Size col = threadIdx.x;
  __shared__ float score[128], delta[128];
  for (Size task = blockIdx.x; task < dest.count / width; task += gridDim.x) {
    const Size row = task / dest.sizes[1], head = task % dest.sizes[1];
    const auto prefix = Query ? a.qs : a.ks;
    Size b = 0;
    while (b + 1 < prefix.count && Size(prefix.at<int>(b + 1)) <= row) ++b;
    if (b + 1 >= prefix.count) continue;
    const Size q0 = a.qs.at<int>(b), q1 = a.qs.at<int>(b+1);
    const Size k0 = a.ks.at<int>(b), k1 = a.ks.at<int>(b+1);
    const Size count = Query ? k1 - k0 : (q1 - q0) * ratio;
    float sum = 0, value = 0;
    for (Size i = 0; i < count; ++i) {
      const Size qr = Query ? row : q0 + i / ratio, kr = Query ? k0 + i : row;
      const Size h = Query ? head : head * ratio + i % ratio;
      const auto distance = static_cast<long long>(q1 - qr) - static_cast<long long>(k1 - kr);
      if ((a.causal && distance > 0) || (a.left >= 0 && distance < -a.left) ||
          (a.right >= 0 && distance > a.right)) continue;
      const Size q = (qr * heads + h) * width + col, k = (kr * groups + h / ratio) * width + col;
      const float x = col < width ? a.q.read(q) : 0, y = col < width ? a.k.read(k) : 0;
      const float grad = col < width ? a.grad.read(q) : 0;
      score[col] = x * y;
      delta[col] = col < width ? grad * (a.v.read(k) - a.out.read(q)) : 0;
      __syncthreads();
      for (int s = 64; s; s >>= 1) {
        if (col < s) { score[col] += score[col+s]; delta[col] += delta[col+s]; }
        __syncthreads();
      }
      const float p = expf(score[0] * a.scale - a.lse.read(h * a.q.sizes[0] + qr));
      sum += p * delta[0] * a.scale * (Query ? y : x);
      value += p * grad;
      __syncthreads();
    }
    if (col < width) {
      dest.write(task * width + col, sum);
      if constexpr (!Query) dv.write(task * width + col, value);
    }
  }
}
struct Native final : Logical<contracts::FlashAttnVarlenBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.q.size(2) || a.q.size(2) > 128 || v.window_size.size() != 2)
      return Support::No("packed VJP requires two window bounds and head size <= 128");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<Stream>(ctx.stream);
    GradData d{Floating(a.q), Floating(a.k), Floating(a.v), Floating(a.out), Floating(a.grad_out),
               Floating(a.softmax_lse), View(a.cu_seqlens_q), View(a.cu_seqlens_k),
               v.window_size[0], v.window_size[1],
               float(v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(2))))), v.causal};
    const auto grid = [](const Tensor &x) { return std::min<Size>(65535,x.size(0)*x.size(1)); };
    if (grid(a.dq)) backward<true><<<grid(a.dq),128,0,stream>>>(d, Floating(a.dq), Floating());
    check_launch();
    if (grid(a.dk)) backward<false><<<grid(a.dk),128,0,stream>>>(d, Floating(a.dk), Floating(a.dv));
    check_launch();
  }
};
} // namespace
