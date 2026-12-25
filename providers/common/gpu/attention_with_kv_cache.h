#pragma once
#include "attention.h"
#include <infini/ops/contracts/attention_with_kv_cache.h>

namespace {
struct Native final : ShortAttention<contracts::FlashAttnWithKvcache> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.k || a.v || a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
        a.alibi_slopes || a.softmax_lse || a.block_table || v.softcap != 0 || v.num_splits ||
        a.q.ndim() != 4 || a.k_cache.ndim() != 4 || a.k_cache.size(1) > 128 ||
        a.k_cache.size(0) != a.q.size(0) ||
        (a.cache_seqlens && a.cache_seqlens->numel() != a.q.size(0)))
      return Support::No("short read-only dense KV attention only");
    return accepts(ctx, a, v, a.k_cache);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    Attention d{};
    d.rows = a.q.size(1);
    d.capacity = a.k_cache.size(1);
    if (a.cache_seqlens) d.lengths = static_cast<const int *>(a.cache_seqlens->data());
    submit(ctx, a, v, a.k_cache, a.v_cache, d);
  }
};
} // namespace
