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
    if (auto status = active_domain(c); !status) return status;
    if (a.q.dtype() != DataType::kFloat32) return Support::No("domain.dtype: q requires FP32");
    if (a.q.size(-1) > 256) return Support::No("domain.shape: head width exceeds 256");
    if (a.alibi_slopes) return Support::No("domain.optional: alibi_slopes must be absent");
    if (a.softmax_lse) return Support::No("domain.optional: softmax_lse must be absent");
    if (!a.block_table) return Support::No("domain.optional: block_table is required");
    if (!a.cache_seqlens) return Support::No("domain.optional: cache_seqlens is required");
    if (a.k) return Support::No("domain.optional: k must be absent");
    if (a.v) return Support::No("domain.optional: v must be absent");
    if (a.rotary_cos) return Support::No("domain.optional: rotary_cos must be absent");
    if (a.rotary_sin) return Support::No("domain.optional: rotary_sin must be absent");
    if (a.cache_batch_idx) return Support::No("domain.optional: cache_batch_idx must be absent");
    if (a.cache_leftpad) return Support::No("domain.optional: cache_leftpad must be absent");
    if (v.softcap != 0) return Support::No("domain.attribute: softcap must be zero");
    if (!all_dense({&a.q, &a.k_cache, &a.v_cache, &a.out, &*a.block_table, &*a.cache_seqlens}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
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
