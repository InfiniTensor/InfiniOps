#include "../../paged.h"

void launch_bang_paged_causal_prefill_strided(BangPaged, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_paged_causal_prefill_strided(BangPaged a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  paged_attention<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/paged_causal_prefill.h>
namespace {
struct Native final : Numeric<contracts::PagedCausalPrefill> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU PagedCausalPrefill exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.k.size(3) <= 1024 && a.v.size(3) <= 1024;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangPaged desc{};
    desc.q = array_of(a.q);
    desc.k = array_of(a.k);
    desc.v = array_of(a.v);
    desc.out = array_of(a.out);
    desc.rows = int(a.q.size(0));
    desc.batch = int(a.block_table.size(0));
    desc.heads = int(a.q.size(-2));
    desc.page_count = int(a.block_table.size(1));
    desc.scale = float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1)))));
    desc.pages = array_of(a.block_table);
    desc.q_prefix = array_of(a.cu_seqlens_q);
    desc.k_prefix = array_of(a.cu_seqlens_k);
    launch_bang_paged_causal_prefill_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
