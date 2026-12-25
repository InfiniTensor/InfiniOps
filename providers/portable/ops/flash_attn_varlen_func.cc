#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "attention.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::FlashAttnVarlenFunc> {
  static bool accepts(const Args &a, const Attrs &) {
    return !a.alibi_slopes && !a.block_table && !a.softmax_lse && a.q.ndim() == 3 && a.k.ndim() == 3 &&
           a.cu_seqlens_q.numel() && a.k.size(0) <= max_work / std::max<std::size_t>(1, a.q.numel());
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &qs = f[a.cu_seqlens_q], &ks = f[a.cu_seqlens_k];
    const Index width = a.q.size(-1);
    if (qs[0] != 0 || ks[0] != 0 || qs[qs.size() - 1] != a.q.size(0) || ks[ks.size() - 1] != a.k.size(0))
      throw std::invalid_argument("invalid packed offsets");
    for (std::size_t b = 1; b < qs.size(); ++b) {
      const Index q = qs[b - 1], k = ks[b - 1], rows = qs[b] - q, keys = ks[b] - k;
      if (rows < 0 || keys < 0 || rows > v.max_seqlen_q || keys > v.max_seqlen_k ||
          q + rows > Index(a.q.size(0)) || k + keys > Index(a.k.size(0)))
        throw std::out_of_range("packed sequence length");
      attend(f[a.q], f[a.k], f[a.v], f[a.out], q, k, rows, keys, a.q.size(1), a.k.size(1), width,
             v.softmax_scale.value_or(1 / std::sqrt(double(width))), v.causal, v.window_size);
    }
  }
};
} // namespace
struct portable_flash_attn_varlen_func final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::FlashAttnVarlenFunc, Logic>(registry, "flash_attn_varlen_func");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_flash_attn_varlen_func)
