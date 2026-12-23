#pragma once

#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>
#include <initializer_list>

namespace infini::ops::rules {
namespace paged_detail {
inline bool floating(DataType type) {
  return type == DataType::kFloat16 || type == DataType::kBFloat16 || type == DataType::kFloat32;
}

inline bool pages(const Tensor &k, const Tensor &v) {
  return k.ndim() == 4 && v.ndim() == 4 && k.size(0) && k.size(1) && k.size(2) &&
         k.size(3) && v.size(3) && k.size(0) == v.size(0) && k.size(1) == v.size(1) &&
         k.size(2) == v.size(2) && floating(k.dtype()) && k.dtype() == v.dtype();
}

// Independent views may share an allocation. The bounding spans of two
// narrow columns overlap even though their element sets are disjoint.
// Prove the union of both columns fits an injective outer layout.
inline bool separate_columns(const Tensor &k, const Tensor &v) {
  if (!k.data() || !v.data() || k.strides() != v.strides() || k.stride(3) != 1)
    return false;
  const auto ka = reinterpret_cast<std::uintptr_t>(k.data());
  const auto va = reinterpret_cast<std::uintptr_t>(v.data());
  const auto delta = (ka < va ? va - ka : ka - va) / k.element_size();
  const auto first = ka < va ? k.size(3) : v.size(3);
  const auto last = ka < va ? v.size(3) : k.size(3);
  if (delta < first || delta > unary_detail::max_span - last) return false;
  std::size_t span = delta + last;
  for (int i = 2; i >= 0; --i) {
    if (k.size(i) == 1) continue;
    const auto stride = static_cast<std::size_t>(k.stride(i));
    if (stride < span || !unary_detail::extend_span(span, k.size(i) - 1, stride))
      return false;
  }
  return true;
}

inline Support storage(std::initializer_list<const Tensor *> reads, const Tensor &out,
                       bool execution) {
  auto result = stateful_detail::view(out, true, execution);
  if (!result) return result;
  for (const auto *read : reads) {
    if (!(result = stateful_detail::view(*read, false, execution))) return result;
    if (!(result = stateful_detail::relationship(*read, out, execution))) return result;
  }
  return Support::Yes();
}

inline bool attention(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &table,
                      const Tensor &out, std::size_t batch, std::int64_t bound,
                      const std::optional<double> &scale) {
  const auto h = q.ndim() - 2;
  return pages(k, v) && batch && q.size(0) && q.size(h) && q.size(h) % k.size(2) == 0 &&
         q.size(h + 1) == k.size(3) && q.dtype() == k.dtype() && out.dtype() == q.dtype() &&
         out.ndim() == q.ndim() && out.size(0) == q.size(0) && out.size(h) == q.size(h) &&
         out.size(h + 1) == v.size(3) && (!scale || std::isfinite(*scale)) &&
         table.dtype() == DataType::kInt32 && table.ndim() == 2 && table.size(0) == batch &&
         table.size(1) && table.size(1) <= std::size_t(INT32_MAX) / k.size(1) &&
         k.size(0) <= std::size_t(INT32_MAX) && bound >= 0 &&
         std::uint64_t(bound) <= table.size(1) * k.size(1);
}
} // namespace paged_detail

template <unsigned Version, class Args, class Attrs>
Support paged_write(const Context &, const Args &a, const Attrs &, bool execution, bool) {
  static_assert(Version == 2);
  const auto &k = a.key, &v = a.value, &slots = a.slot_mapping;
  const auto &kc = a.key_cache, &vc = a.value_cache;
  if (!paged_detail::pages(kc, vc) || k.ndim() != 3 || v.ndim() != 3 ||
      slots.ndim() != 1 || slots.dtype() != DataType::kInt64 ||
      slots.size(0) > k.size(0) || slots.size(0) > v.size(0) ||
      k.size(1) != kc.size(2) || v.size(1) != vc.size(2) ||
      k.size(2) != kc.size(3) || v.size(2) != vc.size(3) ||
      k.dtype() != kc.dtype() || v.dtype() != vc.dtype() ||
      kc.size(0) > std::size_t(INT64_MAX) / kc.size(1))
    return Support::No("invalid paged write, cache dimensions or slot vector");
  for (const Tensor *dst : {&kc, &vc}) {
    auto result = paged_detail::storage({&k, &v, &slots}, *dst, execution);
    if (!result) return result;
  }
  auto result = stateful_detail::relationship(kc, vc, execution);
  return result || paged_detail::separate_columns(kc, vc) ? Support::Yes() : result;
}

template <unsigned Version, class Args, class Attrs>
Support paged_prefill(const Context &, const Args &a, const Attrs &at, bool execution, bool) {
  static_assert(Version == 2);
  const auto &cq = a.cu_seqlens_q, &ck = a.cu_seqlens_k;
  if (a.q.ndim() != 3 || cq.ndim() != 1 || cq.size(0) < 2 || cq.shape() != ck.shape() ||
      cq.dtype() != DataType::kInt32 || ck.dtype() != DataType::kInt32 ||
      a.q.size(0) > std::size_t(INT32_MAX) || at.max_seqlen_q <= 0 ||
      std::uint64_t(at.max_seqlen_q) > a.q.size(0) || at.max_seqlen_k <= 0 ||
      !paged_detail::attention(a.q, a.k, a.v, a.block_table, a.out, cq.size(0) - 1,
                               at.max_seqlen_k, at.softmax_scale))
    return Support::No("invalid packed queries, paged key/value geometry or prefix bounds");
  return paged_detail::storage({&a.q, &a.k, &a.v, &cq, &ck, &a.block_table}, a.out, execution);
}

template <unsigned Version, class Args, class Attrs>
Support paged_decode(const Context &, const Args &a, const Attrs &at, bool execution, bool) {
  static_assert(Version == 2);
  if (a.q.ndim() != 4 || a.q.size(1) != 1 || a.cache_seqlens.ndim() != 1 ||
      a.cache_seqlens.size(0) != a.q.size(0) || a.cache_seqlens.dtype() != DataType::kInt32 ||
      !paged_detail::attention(a.q, a.k_cache, a.v_cache, a.block_table, a.out,
                               a.q.size(0), at.logical_kv_upper_bound, at.softmax_scale) ||
      a.out.size(1) != 1)
    return Support::No("invalid decode geometry, page table or device length vector");
  return paged_detail::storage({&a.q, &a.k_cache, &a.v_cache, &a.cache_seqlens, &a.block_table},
                               a.out, execution);
}
} // namespace infini::ops::rules
