#pragma once
#include <infini/ops/rules/scalar_value_v1.h>
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support rotary_embedding_host_positions(const Context &ctx, const Args &args, const Attrs &attrs,
                                        bool require_storage, bool) {
  static_assert(Version == 1, "unsupported host rotary rule");
  const auto &q = args.query;
  const auto &k = args.key;
  const auto &cache = args.cos_sin_cache;
  const auto rows = attrs.positions.size();
  if (!rows || attrs.head_size <= 0 || attrs.head_size % 2 || cache.ndim() != 2 ||
      cache.size(1) != std::size_t(attrs.head_size))
    return Support::No("invalid host RoPE dimensions");
  for (const auto position : attrs.positions)
    if (position < 0 || std::size_t(position) >= cache.size(0))
      return Support::No("host RoPE position is outside the phase table");
  const auto width = std::size_t(attrs.head_size);
  if (q.ndim() != 2 || k.ndim() != 2 || q.size(0) != rows || k.size(0) != rows ||
      !q.size(1) || !k.size(1) || q.size(1) % width || k.size(1) % width || q.size(1) % k.size(1) ||
      !scalar_detail::floating_storage(q.dtype()) || q.dtype() != k.dtype() || q.dtype() != cache.dtype() ||
      q.device() != ctx.device || k.device() != ctx.device || cache.device() != ctx.device ||
      !q.IsContiguous() || !k.IsContiguous() || !cache.IsContiguous())
    return Support::No("host RoPE requires contiguous query, key and phase on the same device");
  using namespace unary_detail;
  if (auto support = validate_storage(cache, q, require_storage, Aliasing::Disjoint); !support) return support;
  if (auto support = validate_storage(cache, k, require_storage, Aliasing::Disjoint); !support) return support;
  return validate_storage(q, k, require_storage, Aliasing::Disjoint);
}
}
