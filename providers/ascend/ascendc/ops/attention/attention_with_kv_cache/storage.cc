#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_attention_with_kv_cache(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, GM_ADDR lengths, GM_ADDR queries,
    GM_ADDR pages, int64_t columns, int64_t page, int64_t batch, int64_t tokens,
    int64_t hq, int64_t hk, int64_t width, float scale, int64_t left, int64_t right, int causal) {
  using namespace infini_vector;
  Math math;
  for (int64_t b = 0; b < batch; ++b) {
    int64_t begin = b * tokens, end = begin + tokens;
    int64_t start = 0, length = get<int32_t>(lengths, b);
    for (int64_t t = begin; t < end; ++t)
      for (int64_t h = 0; h < hq; ++h)
        attention_row(math, q, k, v, out, pages, b * columns, page, start, length,
                      length - (end - t), t * hq + h, h / (hq / hk), hk, width,
                      scale, left, right, causal);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "aclrtlaunch_infini_storage_attention_with_kv_cache.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FlashAttnWithKvcache> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q.dtype() == DataType::kFloat32 && a.q.size(-1) <= 256 &&
                        !a.alibi_slopes && !a.softmax_lse && a.block_table && a.cache_seqlens &&
                        !a.k && !a.v && !a.rotary_cos && !a.rotary_sin && !a.cache_batch_idx &&
                        !a.cache_leftpad && v.softcap == 0 &&
                        all_dense({&a.q, &a.k_cache, &a.v_cache, &a.out, &*a.block_table, &*a.cache_seqlens}))
        ? Support::Yes() : Support::No("AscendC FlashAttnWithKvcache requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_attention_with_kv_cache(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k_cache), ptr(a.v_cache), ptr(a.out),
        ptr(*a.cache_seqlens), nullptr, ptr(*a.block_table), a.block_table->size(1),
        a.k_cache.size(1), a.q.size(0), a.q.size(1),
        a.q.size(-2), a.k_cache.size(-2), a.q.size(-1),
        float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1))))),
        v.window_size[0], v.window_size[1], v.causal));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
