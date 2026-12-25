#pragma once
#include "paged.h"
#include <infini/ops/contracts/paged_causal_prefill.h>
namespace {
struct Native final : Logical<contracts::PagedCausalPrefill> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    Paging p{};
    p.table = View(a.block_table);
    p.lengths = View(a.cu_seqlens_k);
    p.q_prefix = View(a.cu_seqlens_q);
    submit_paged(ctx, a.q, a.k, a.v, a.out, p,
                 v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(-1)))));
  }
};
} // namespace
