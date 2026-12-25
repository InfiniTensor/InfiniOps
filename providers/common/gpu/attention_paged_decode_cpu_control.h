#pragma once
#include "paged.h"
#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
namespace {
struct Native final : sdk::Implementation<contracts::FlashPagedDecodeCpuControl> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!current(ctx.device.index()) || a.block_table.size(1) > 256)
      return Support::No("host page controls require active device and at most 256 pages per sequence");
    for (const auto *x : {&a.q, &a.k_cache, &a.v_cache, &a.out})
      if (x->device() != ctx.device || std::any_of(x->strides().begin(), x->strides().end(),
                                                 [](auto s) { return s < 0; }))
        return Support::No("requires nonnegative strides on execution device");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto pages = static_cast<const int *>(a.block_table.data());
    for (Size r = 0; r < a.q.size(0); ++r) {
      Paging p{};
      p.row = r;
      p.length = static_cast<const int *>(a.cache_seqlens.data())[r];
      std::copy_n(pages + r * a.block_table.size(1), (p.length - 1) / a.k_cache.size(1) + 1, p.page);
      submit_paged(ctx, a.q, a.k_cache, a.v_cache, a.out, p,
                   v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(-1)))));
    }
  }
};
} // namespace
