#pragma once
#include "device.h"

struct BangAttention {
  const void *q, *k, *v;
  void *out;
  const int *lengths, *q_offsets, *k_offsets;
  int batches, keys, heads, groups, width, rows, capacity, head_count;
  int left, right;
  bool causal, bf16, fp32;
  const int *pages;
  int page_size, page_count;
  float scale;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ float read_feature(const void *data, int i, bool bf16, bool fp32) {
  if (fp32) return static_cast<const float *>(data)[i];
  if (bf16) return unpack_bf16(static_cast<const unsigned short *>(data)[i]);
  return float(static_cast<const half *>(data)[i]);
}

// Each core owns a complete query head. Online softmax needs one vector
// of accumulators even when the caller uses packed, uneven sequences.
__mlu_global__ void attend(BangAttention a) {
  __nram__ float query[128], result[128];
  for (int i = taskId; i < a.head_count; i += taskDim) {
    const int row = i / a.heads;
    const int kv_head = (i % a.heads) / (a.heads / a.groups);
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
    for (int d = 0; d < a.width; ++d) {
      query[d] = read_feature(a.q, i * a.width + d, a.bf16, a.fp32);
      result[d] = 0;
    }
    float peak = -INFINITY, denominator = 0;
    for (int j = 0; j < length; ++j) {
      if ((a.left >= 0 && j < center - a.left) || (a.causal && j > center) ||
          (a.right >= 0 && j > center + a.right)) continue;
      int token = start + j;
      if (a.pages) {
        const int page = a.pages[token / a.page_size];
        if (page < 0 || page >= a.page_count) continue;
        token = page * a.page_size + token % a.page_size;
      }
      const int offset = (token * a.groups + kv_head) * a.width;
      float score = 0;
      for (int d = 0; d < a.width; ++d)
        score += query[d] * read_feature(a.k, offset + d, a.bf16, a.fp32);
      score *= a.scale;
      const float next = peak > score ? peak : score;
      const float rescale = expf(peak - next), weight = expf(score - next);
      denominator = denominator * rescale + weight;
      for (int d = 0; d < a.width; ++d)
        result[d] = result[d] * rescale + weight * read_feature(a.v, offset + d, a.bf16, a.fp32);
      peak = next;
    }
    for (int d = 0; d < a.width; ++d) {
      const float value = denominator == 0 ? 0.f : result[d] / denominator;
      if (a.fp32) static_cast<float *>(a.out)[i * a.width + d] = value;
      else if (a.bf16) static_cast<unsigned short *>(a.out)[i * a.width + d] = pack_bf16(value);
      else static_cast<half *>(a.out)[i * a.width + d] = static_cast<half>(value);
    }
  }
}
inline void submit_attention(BangAttention a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  attend<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
} // namespace
#else
namespace {
template<class C> struct ShortAttention : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support accepts(const Context &ctx, const Args &a, const Attrs &v, const Tensor &k) {
    bool good = active_queue(ctx) && (a.q.dtype() == DataType::kFloat16 ||
        a.q.dtype() == DataType::kBFloat16 || a.q.dtype() == DataType::kFloat32) && a.q.size(-1) && a.q.size(-1) <= 128 &&
        a.q.numel() <= 262144 && k.numel() <= 1048576 && v.window_size.size() == 2 &&
        v.window_size[0] <= 1048576 && v.window_size[1] <= 1048576;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      good = good && t.IsContiguous() && t.device() == ctx.device &&
             (t.dtype() == a.q.dtype() || t.dtype() == DataType::kInt32);
    });
    return good ? Support::Yes() : Support::No("short attention requires dense device FP16/BF16/FP32 data");
  }
  static void submit(const Context &ctx, const Args &a, const Attrs &v,
                     const Tensor &k, const Tensor &values, BangAttention desc, void (*launch)(BangAttention, cnrtQueue_t)) {
    if (!a.q.numel()) return;
    desc.heads = a.q.size(-2);
    desc.groups = k.size(-2);
    desc.width = a.q.size(-1);
    desc.causal = v.causal;
    desc.left = v.window_size[0];
    desc.right = v.window_size[1];
    desc.scale = float(v.softmax_scale.value_or(1.0 / std::sqrt(double(desc.width))));
    desc.q = a.q.data();
    desc.k = k.data();
    desc.v = values.data();
    desc.out = output_of(a.out);
    desc.fp32 = a.q.dtype() == DataType::kFloat32;
    desc.bf16 = a.q.dtype() == DataType::kBFloat16;
    desc.head_count = a.q.numel() / desc.width;
    launch(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
