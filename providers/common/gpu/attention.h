#pragma once
#include "half.h"

namespace {
// One thread per output element. Bounded dense attention for short sequences
// that do not satisfy the fused library's head size or mask restrictions.
struct Attention {
  int batches, queries, keys, heads, groups, width, rows, capacity;
  int left, right;
  bool causal;
  float scale;
  const int *lengths, *q_offsets, *k_offsets;
};

template<class T>
__global__ void attend(const T *q, const T *k, const T *v, T *out, Attention a, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const int row = i / a.width / a.heads;
    const int head = i / a.width % a.heads;
    const int column = i % a.width;
    const int kv_head = head / (a.heads / a.groups);
    int b = 0, start = 0, center = 0, length = 0;
    if (a.q_offsets) {
      while (b < a.batches && row >= a.q_offsets[b + 1]) ++b;
      if (b == a.batches) continue;
      start = a.k_offsets[b];
      if (start < 0 || a.k_offsets[b + 1] < start || a.k_offsets[b + 1] > a.keys) continue;
      length = a.k_offsets[b + 1] - start;
      center = row + length - a.q_offsets[b + 1];
    } else {
      b = row / a.rows;
      start = b * a.capacity;
      length = a.lengths ? a.lengths[b] : a.capacity;
      if (length < 0 || length > a.capacity) continue;
      center = row % a.rows + length - a.rows;
    }
    float peak = -INFINITY, denominator = 0, value = 0;
    for (int j = 0; j < length; ++j) {
      if ((a.left >= 0 && j < center - a.left) || (a.causal && j > center) ||
          (a.right >= 0 && j > center + a.right)) continue;
      const int offset = ((start + j) * a.groups + kv_head) * a.width;
      float score = 0;
      for (int d = 0; d < a.width; ++d)
        score += float(q[i - column + d]) * float(k[offset + d]);
      score *= a.scale;
      const float next = fmaxf(peak, score);
      const float rescale = expf(peak - next), weight = expf(score - next);
      denominator = denominator * rescale + weight;
      value = value * rescale + weight * float(v[offset + column]);
      peak = next;
    }
    out[i] = T(denominator == 0 ? 0.f : value / denominator);
  }
}

template<class C> struct ShortAttention : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support accepts(const Context &ctx, const Args &a, const Attrs &v, const Tensor &k) {
    bool good = current(ctx.device.index()) && (a.q.dtype() == DataType::kFloat16 ||
        a.q.dtype() == DataType::kBFloat16 || a.q.dtype() == DataType::kFloat32) &&
        a.q.size(-1) && a.q.size(-1) <= 128 &&
        a.q.numel() <= 262144 && k.numel() <= 1048576 && v.window_size.size() == 2 &&
        v.window_size[0] <= 1048576 && v.window_size[1] <= 1048576;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      good = good && t.IsContiguous() && t.device() == ctx.device &&
             (t.dtype() == a.q.dtype() || t.dtype() == DataType::kInt32);
    });
    return good ? Support::Yes() : Support::No("short attention requires dense device FP16/BF16/FP32 data");
  }
  static void submit(const Context &ctx, const Args &a, const Attrs &v,
                     const Tensor &k, const Tensor &values, Attention desc) {
    if (!a.q.numel()) return;
    desc.heads = a.q.size(-2);
    desc.groups = k.size(-2);
    desc.width = a.q.size(-1);
    desc.causal = v.causal;
    desc.left = v.window_size[0];
    desc.right = v.window_size[1];
    desc.scale = float(v.softmax_scale.value_or(1.0 / std::sqrt(double(desc.width))));
    auto launch = [&](auto sample) {
      using T = decltype(sample);
      attend<T><<<blocks(a.q.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
          static_cast<const T *>(a.q.data()), static_cast<const T *>(k.data()),
          static_cast<const T *>(values.data()), static_cast<T *>(const_cast<void *>(a.out.data())),
          desc, int(a.q.numel()));
    };
    if (a.q.dtype() == DataType::kFloat16) launch(__half(0.0f));
    else if (a.q.dtype() == DataType::kBFloat16) launch(BFloat(0.0f));
    else launch(0.0f);
    check_launch();
  }
};
} // namespace
