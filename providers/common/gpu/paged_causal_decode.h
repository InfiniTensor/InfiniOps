#pragma once
#include "paged.h"
#include <infini/ops/contracts/paged_causal_decode.h>
namespace {
struct Native final : Logical<contracts::PagedCausalDecode> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    Paging p{};
    p.table = View(a.block_table);
    p.lengths = View(a.cache_seqlens);
    submit_paged(ctx, a.q, a.k_cache, a.v_cache, a.out, p,
                 v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(-1)))));
  }
};
} // namespace
