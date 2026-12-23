#pragma once
#include <infini/ops/rules/flash_attn_with_kvcache_v1.h>
#include <optional>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support attention_paged_decode_cpu_control(const Context &ctx, const Args &a,
                                           const Attrs &at, bool storage, bool flag) {
  static_assert(Version == 1, "unsupported CPU-control paged decode version");
  if (a.cache_seqlens.device().type() != Device::Type::kCpu ||
      a.block_table.device().type() != Device::Type::kCpu)
    return Support::No("paged decode controls must reside on CPU");
  if (a.q.ndim() != 4 || a.q.size(1) != 1 || a.block_table.ndim() != 2 ||
      a.cache_seqlens.ndim() != 1 || !a.cache_seqlens.IsContiguous() ||
      !a.block_table.IsContiguous())
    return Support::No("paged decode requires one query token and contiguous host controls");
  const Tensor lengths(nullptr, a.cache_seqlens.shape(), DataType::kInt32, ctx.device);
  const Tensor table(nullptr, a.block_table.shape(), DataType::kInt32, ctx.device);
  struct GeometryArgs {
    const Tensor &q, &k_cache, &v_cache, &out;
    std::optional<Tensor> cache_seqlens, block_table, k, v, rotary_cos, rotary_sin,
        cache_batch_idx, cache_leftpad, alibi_slopes, softmax_lse;
  } geometry{a.q, a.k_cache, a.v_cache, a.out, lengths, table,
             {}, {}, {}, {}, {}, {}, {}, {}};
  struct GeometryAttrs {
    int64_t logical_kv_upper_bound;
    std::optional<double> softmax_scale;
    bool causal;
    std::vector<int64_t> window_size;
    double softcap;
    bool rotary_interleaved;
    int64_t num_splits;
  } attrs{0, at.softmax_scale, false, {-1, -1}, 0., true, 0};
  if (at.logical_kv_upper_bound < 0)
    return Support::No("paged decode logical bound must be nonnegative");
  auto valid = flash_attn_with_kvcache<1>(ctx, geometry, attrs, false, flag);
  if (!valid) return valid;
  if (a.cache_seqlens.dtype() != DataType::kInt32 || a.block_table.dtype() != DataType::kInt32)
    return Support::No("paged decode host controls must be int32");
  for (const auto *read : {&a.q, &a.k_cache, &a.v_cache, &a.cache_seqlens, &a.block_table}) {
    valid = stateful_detail::view(*read, false, storage);
    if (!valid) return valid;
  }
  valid = stateful_detail::view(a.out, true, storage);
  if (!valid) return valid;
  for (const auto *read : {&a.q, &a.k_cache, &a.v_cache, &a.cache_seqlens, &a.block_table}) {
    if (read->device() != a.out.device()) continue;
    valid = stateful_detail::relationship(*read, a.out, storage);
    if (!valid) return valid;
  }
  const auto *lens = static_cast<const int32_t *>(a.cache_seqlens.data());
  const auto *pages = static_cast<const int32_t *>(a.block_table.data());
  const auto capacity = a.k_cache.size(1) * a.block_table.size(1);
  const auto bound = at.logical_kv_upper_bound && std::uint64_t(at.logical_kv_upper_bound) < capacity
                         ? static_cast<std::size_t>(at.logical_kv_upper_bound) : capacity;
  if (lens) for (std::size_t b = 0; b < a.q.size(0); ++b) {
    if (lens[b] <= 0 || static_cast<std::size_t>(lens[b]) > bound)
      return Support::No("paged decode host length is outside the logical bound");
    if (pages) {
      const auto used = (static_cast<std::size_t>(lens[b]) - 1) / a.k_cache.size(1) + 1;
      for (std::size_t j = 0; j < used; ++j) {
        const auto page = pages[b * a.block_table.size(1) + j];
        if (page < 0 || static_cast<std::size_t>(page) >= a.k_cache.size(0))
          return Support::No("paged decode host page is outside the cache");
      }
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
