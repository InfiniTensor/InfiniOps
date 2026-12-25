#include "../../attention.h"

void launch_bang_flash_attn_varlen_func(BangAttention, cnrtQueue_t);
#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_flash_attn_varlen_func(BangAttention a, cnrtQueue_t queue) {
  submit_attention(a, queue);
}
#else
#include <infini/ops/contracts/flash_attn_varlen_func.h>

namespace {
struct Native final : ShortAttention<contracts::FlashAttnVarlenFunc> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.alibi_slopes || a.softmax_lse || a.block_table || a.k.ndim() != 3 ||
        a.cu_seqlens_q.numel() > 257 || a.k.size(0) > 256)
      return Support::No("short packed attention only");
    return accepts(ctx, a, v, a.k);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangAttention d{};
    d.batches = a.cu_seqlens_q.numel() - 1;
    d.keys = a.k.size(0);
    d.q_offsets = static_cast<const int *>(a.cu_seqlens_q.data());
    d.k_offsets = static_cast<const int *>(a.cu_seqlens_k.data());
    submit(ctx, a, v, a.k, a.v, d, launch_bang_flash_attn_varlen_func);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
