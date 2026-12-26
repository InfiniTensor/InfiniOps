#include "../../paged.h"

void launch_bang_paged_causal_decode_strided(BangPaged, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Each task owns one query head. Gather only its live KV rows, with the
// descriptor's token stride (PBHD or PHBD). Keep both reductions in order.
__mlu_global__ void decode_bf16_128(BangPaged a) {
  constexpr int width = 128, block = 16, bytes = width * sizeof(unsigned short);
  __nram__ unsigned short keys[block * width], vals[block * width], words[width];
  __nram__ float query[width], result[width];
  for (int h = taskId; h < a.heads; h += taskDim) {
    const int group = h / (a.heads / 8);
    const int count = integer(a.lengths, 0);
    __memcpy(words, static_cast<const unsigned short *>(a.q.data) + h*a.q.stride[2],
             bytes, GDRAM2NRAM);
    for (int d = 0; d < width; ++d) {
      query[d] = unpack_bf16(words[d]);
      result[d] = 0;
    }
    float peak = -INFINITY, sum = 0;
    for (int page = 0; page < a.page_count && page*block < count; ++page) {
      const int p = integer(a.pages, page);
      if (p < 0 || p >= a.k.shape[0]) continue;
      const int left = count - page*block;
      const int live = left < block ? left : block;
      const auto *k = static_cast<const unsigned short *>(a.k.data) +
                      p*a.k.stride[0] + group*a.k.stride[2];
      const auto *v = static_cast<const unsigned short *>(a.v.data) +
                      p*a.v.stride[0] + group*a.v.stride[2];
      __memcpy(keys, k, bytes, GDRAM2NRAM, bytes, a.k.stride[1]*2, live-1);
      __memcpy(vals, v, bytes, GDRAM2NRAM, bytes, a.v.stride[1]*2, live-1);
      for (int t = 0; t < live; ++t) {
        float score = 0;
        for (int d = 0; d < width; ++d)
          score += query[d]*unpack_bf16(keys[t*width+d]);
        score *= a.scale;
        const float next = fmaxf(peak, score);
        const float decay = expf(peak-next), weight = expf(score-next);
        sum = sum*decay + weight;
        for (int d = 0; d < width; ++d)
          result[d] = result[d]*decay + weight*unpack_bf16(vals[t*width+d]);
        peak = next;
      }
    }
    for (int d = 0; d < width; ++d)
      words[d] = pack_bf16(sum > 0 ? result[d]/sum : 0.f);
    __memcpy(static_cast<unsigned short *>(a.out.data) + h*a.out.stride[2],
             words, bytes, NRAM2GDRAM);
  }
}

bool cache128(const BangArray &x) {
  return x.shape[3] == 128 && x.stride[3] == 1 &&
         ((x.stride[1] == 1024 && x.stride[2] == 128) ||
          (x.stride[1] == 128 && x.stride[2] == 2048)) &&
         (x.shape[0] == 1 || x.stride[0] == 16384);
}
} // namespace

void launch_bang_paged_causal_decode_strided(BangPaged a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.batch == 1 && (a.heads == 16 || a.heads == 40) && a.q.type == kBangBF16 &&
      a.k.shape[1] == 16 && a.k.shape[2] == 8 && cache128(a.k) && cache128(a.v) &&
      a.q.stride[3] == 1 && a.out.stride[3] == 1 &&
      ((reinterpret_cast<uintptr_t>(a.q.data) | reinterpret_cast<uintptr_t>(a.out.data) |
        reinterpret_cast<uintptr_t>(a.k.data) | reinterpret_cast<uintptr_t>(a.v.data) |
        uintptr_t(a.q.stride[2]*2) | uintptr_t(a.out.stride[2]*2)) & 63) == 0)
    decode_bf16_128<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  else
    paged_attention<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/paged_causal_decode.h>
namespace {
struct Native final : Numeric<contracts::PagedCausalDecode> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU PagedCausalDecode exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.k_cache.size(3) <= 1024 && a.v_cache.size(3) <= 1024;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangPaged desc{};
    desc.q = array_of(a.q);
    desc.k = array_of(a.k_cache);
    desc.v = array_of(a.v_cache);
    desc.out = array_of(a.out);
    desc.rows = int(a.q.size(0));
    desc.batch = int(a.block_table.size(0));
    desc.heads = int(a.q.size(-2));
    desc.page_count = int(a.block_table.size(1));
    desc.scale = float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1)))));
    desc.pages = array_of(a.block_table);
    desc.lengths = array_of(a.cache_seqlens);
    launch_bang_paged_causal_decode_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
