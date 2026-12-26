#include <cuda_runtime.h>
#include "../../../../../common/gpu/paged_causal_decode.h"

namespace {
// One block per query head. Four groups compute independent scores, while
// each output column still consumes those scores in the original key order.
__global__ void decode_bf16_pages(const BFloat *q, const BFloat *k, const BFloat *v,
                                  BFloat *out, const int *lengths, const int *table,
                                  float scale) {
  __shared__ float dots[4];
  const unsigned head = blockIdx.x, col = threadIdx.x;
  const unsigned lane = col % 32, group = col / 32;
  const Size length = lengths[0];
  float query[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    query[i] = float(q[head * 128 + lane + 32 * i]);

  float peak = -INFINITY, denom = 0, sum = 0;
  for (Size first = 0; first < length; first += 16) {
    const Size page = table[first / 16];
    const Size base = page * 16 * 1024 + (head / 2) * 128;
    const unsigned count = length - first < 16 ? unsigned(length - first) : 16;
    for (unsigned pos = 0; pos < count; pos += 4) {
      const unsigned valid = count - pos < 4 ? count - pos : 4;
      const Size offset = base + pos * 1024;
      float products[4] = {};
      if (group < valid) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          products[i] += query[i] * float(k[offset + group * 1024 + lane + 32 * i]);
      }
      // Preserve attend_pages' 64, 32, 16, ..., 1 reduction tree.
      float dot = (products[0] + products[2]) + (products[1] + products[3]);
      #pragma unroll
      for (int step = 16; step; step >>= 1)
        dot += __shfl_down(dot, step, 32);
      if (lane == 0) dots[group] = dot;
      __syncthreads();
      #pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        if (i < valid) {
          const float score = dots[i] * scale;
          const float next = fmaxf(peak, score), old = expf(peak - next);
          // DTK contracts score - next, but uses a rounded score for fmaxf.
          const float w = expf(fmaf(dots[i], scale, -next));
          // Match DTK attend_pages: round w * value before the fused update.
          denom = fmaf(denom, old, w);
          sum = fmaf(sum, old, w * float(v[offset + i * 1024 + col]));
          peak = next;
        }
      }
      __syncthreads();
    }
  }
  out[head * 128 + col] = BFloat(denom ? sum / denom : 0);
}

bool packed_cache(const Tensor &t) {
  return t.stride(3) == 1 && t.stride(2) == 128 &&
         t.stride(1) == 1024 && t.stride(0) == 16 * 1024;
}

struct Decode final : Logical<contracts::PagedCausalDecode> {
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (a.q.dtype() != DataType::kBFloat16 || a.q.size(0) != 1 ||
        a.q.size(2) != 16 || a.q.size(3) != 128 || a.v_cache.size(3) != 128 ||
        a.k_cache.size(1) != 16 || a.k_cache.size(2) != 8 ||
        a.q.stride(3) != 1 || a.q.stride(2) != 128 ||
        a.out.stride(3) != 1 || a.out.stride(2) != 128 ||
        a.block_table.stride(1) != 1 || !packed_cache(a.k_cache) || !packed_cache(a.v_cache)) {
      Native{}.execute(ctx, a, attrs);
      return;
    }
    decode_bf16_pages<<<16, 128, 0, static_cast<Stream>(ctx.stream)>>>(
        static_cast<const BFloat *>(a.q.data()), static_cast<const BFloat *>(a.k_cache.data()),
        static_cast<const BFloat *>(a.v_cache.data()), static_cast<BFloat *>(const_cast<void *>(a.out.data())),
        static_cast<const int *>(a.cache_seqlens.data()), static_cast<const int *>(a.block_table.data()),
        float(attrs.softmax_scale.value_or(1.0 / std::sqrt(128.0))));
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Decode)
