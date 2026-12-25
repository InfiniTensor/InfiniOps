#include "../../attention.h"

void launch_bang_attention_with_kv_cache(BangAttention, cnrtQueue_t);
#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_attention_with_kv_cache(BangAttention a, cnrtQueue_t queue) {
  submit_attention(a, queue);
}
#else
#include <infini/ops/contracts/attention_with_kv_cache.h>

namespace {
struct Native final : ShortAttention<contracts::FlashAttnWithKvcache> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.k || a.v || a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
        a.alibi_slopes || a.softmax_lse || v.softcap != 0 || v.num_splits ||
        a.q.ndim() != 4 || a.k_cache.ndim() != 4 || a.k_cache.size(1) > 128 ||
        (!a.block_table && a.k_cache.size(0) != a.q.size(0)) ||
        (a.block_table && (!a.k_cache.size(1) || a.block_table->size(1) > 256)) ||
        (a.cache_seqlens && a.cache_seqlens->numel() != a.q.size(0)))
      return Support::No("short read-only dense or paged KV attention only");
    return accepts(ctx, a, v, a.k_cache);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangAttention d{};
    d.rows = a.q.size(1);
    d.capacity = a.k_cache.size(1);
    if (a.block_table) {
      d.pages = static_cast<const int *>(a.block_table->data());
      d.page_size = a.k_cache.size(1);
      d.page_count = a.k_cache.size(0);
      d.capacity = int(a.block_table->size(1)) * d.page_size;
    }
    if (a.cache_seqlens) d.lengths = static_cast<const int *>(a.cache_seqlens->data());
    submit(ctx, a, v, a.k_cache, a.v_cache, d, launch_bang_attention_with_kv_cache);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
