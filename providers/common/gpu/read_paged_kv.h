#pragma once
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "paged.h"

namespace {
// Single-token causal and full attention see the same key range.
struct Paged final : Logical<contracts::FlashAttnWithKvcache> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.block_table || !a.cache_seqlens || a.q.size(1) != 1 || a.k || a.v ||
        a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
        a.alibi_slopes || a.softmax_lse || v.softcap || v.num_splits ||
        v.window_size.size() != 2 || v.window_size[0] != -1 ||
        a.cache_seqlens->numel() != a.q.size(0))
      return Support::No("requires one read-only query per paged sequence without a left window");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    Paging pages{};
    pages.table = View(a.block_table);
    pages.lengths = View(a.cache_seqlens);
    submit_paged(ctx, a.q, a.k_cache, a.v_cache, a.out, pages,
                 v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(-1)))));
  }
};
} // namespace
