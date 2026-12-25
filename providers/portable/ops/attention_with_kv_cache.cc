#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "attention.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::FlashAttnWithKvcache> {
  static bool accepts(const Args &a, const Attrs &v) {
    return !a.k && !a.v && !a.rotary_cos && !a.rotary_sin && !a.cache_batch_idx && !a.cache_leftpad &&
           !a.alibi_slopes && !a.softmax_lse && !v.softcap && a.q.ndim() == 4 && a.k_cache.ndim() == 4 &&
           (a.block_table ? (a.cache_seqlens && a.k_cache.size(1) > 0 &&
                             a.block_table->size(1) <=
                                 max_work / a.k_cache.size(1) / std::max<std::size_t>(1, a.q.numel()))
                          : a.q.size(0) == a.k_cache.size(0)) &&
           a.q.size(0) <= max_elements &&
           a.k_cache.size(1) <= max_work / std::max<std::size_t>(1, a.q.numel());
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    const Index rows = a.q.size(1), page = a.k_cache.size(1), width = a.q.size(-1);
    const Index columns = a.block_table ? a.block_table->size(1) : 1;
    const Index capacity = page * columns;
    for (std::size_t b = 0; b < a.q.size(0); ++b) {
      const Index keys = f.optional(a.cache_seqlens, b, capacity);
      if (keys < 0 || keys > capacity ||
          (v.logical_kv_upper_bound > 0 && keys > v.logical_kv_upper_bound))
        throw std::out_of_range("attention cache length");
      attend(f[a.q], f[a.k_cache], f[a.v_cache], f[a.out], b * rows, b * capacity, rows, keys,
             a.q.size(2), a.k_cache.size(2), width,
             v.softmax_scale.value_or(1 / std::sqrt(double(width))), v.causal, v.window_size,
             a.block_table ? &f[*a.block_table] : nullptr, page, b * columns);
    }
  }
};
} // namespace
struct portable_attention_with_kv_cache final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::FlashAttnWithKvcache, Logic>(registry, "attention_with_kv_cache");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_attention_with_kv_cache)
