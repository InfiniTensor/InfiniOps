#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support flash_attn_with_kvcache(const Context &, const Args &a, const Attrs &at,
                               bool require_storage, bool) {
  static_assert(Version == 1, "unsupported KV attention rule version");
  const auto &q = a.q, &kc = a.k_cache, &vc = a.v_cache;
  if (q.ndim() != 4 || kc.ndim() != 4 || vc.shape() != kc.shape() || a.out.shape() != q.shape())
    return Support::No("KV attention requires rank-four queries, output and matching caches");
  const auto batch = q.size(0), length = q.size(1), heads = q.size(2), dim = q.size(3);
  if (!batch || !length || !heads || !dim || !kc.size(0) || !kc.size(1) || !kc.size(2) ||
      heads % kc.size(2) || dim != kc.size(3) || a.k.has_value() != a.v.has_value() ||
      a.rotary_cos.has_value() != a.rotary_sin.has_value() ||
      at.logical_kv_upper_bound < 0 || at.num_splits < 0 || !std::isfinite(at.softcap) || at.softcap < 0 ||
      (at.softmax_scale && !std::isfinite(*at.softmax_scale)) || at.window_size.size() != 2 ||
      at.window_size[0] < -1 || at.window_size[1] < -1)
    return Support::No("KV attention dimensions, paired inputs, precision options or window are invalid");
  const auto dtype = q.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32) ||
      kc.dtype() != dtype || vc.dtype() != dtype || a.out.dtype() != dtype)
    return Support::No("KV attention requires common floating query/cache/output precision");
  if (a.k && (a.k->ndim() != 4 || a.v->shape() != a.k->shape() || a.k->size(0) != batch ||
      a.k->size(2) != kc.size(2) || a.k->size(3) != dim || a.k->dtype() != dtype || a.v->dtype() != dtype ||
      (a.k->size(1) && !a.cache_seqlens)))
    return Support::No("KV append requires matching data and explicit device cache lengths");
  if (a.rotary_cos && (!a.k || a.rotary_cos->ndim() != 2 ||
      a.rotary_sin->shape() != a.rotary_cos->shape() || !a.rotary_cos->size(0) || !a.rotary_cos->size(1) ||
      a.rotary_cos->size(1) > dim / 2 || a.rotary_cos->dtype() != dtype || a.rotary_sin->dtype() != dtype))
    return Support::No("KV rotary tables require append data and matching tables within the head dimension");
  for (const auto *index : {&a.cache_seqlens, &a.cache_batch_idx, &a.cache_leftpad})
    if (*index && ((*index)->shape() != Tensor::Shape{batch} || (*index)->dtype() != DataType::kInt32))
      return Support::No("KV attention length, cache row and leftpad vectors must be int32 per query batch");
  std::size_t capacity = kc.size(1);
  if (a.block_table) {
    const auto &table = *a.block_table;
    if (table.ndim() != 2 || table.size(0) != batch || table.dtype() != DataType::kInt32 ||
        !table.size(1) || table.size(1) > std::numeric_limits<std::size_t>::max() / kc.size(1) ||
        a.cache_batch_idx)
      return Support::No("KV page table must index query batches without a second dense-row remapping");
    capacity = table.size(1) * kc.size(1);
  } else if (!a.cache_batch_idx && kc.size(0) < batch) {
    return Support::No("KV cache has too few dense batch rows");
  }
  const auto bound = at.logical_kv_upper_bound ? std::uint64_t(at.logical_kv_upper_bound) : capacity;
  if (bound > capacity || (!a.cache_seqlens && bound != capacity))
    return Support::No("KV logical bound must cover full implicit lengths and fit cache capacity");
  // Device lengths are not read here. Reject shapes that cannot fit even
  // when the starting length is zero.
  if (a.k && a.k->size(1) > bound)
    return Support::No("KV append exceeds the effective cache bound");
  if (a.rotary_cos) {
    const auto rows = a.rotary_cos->size(0);
    const bool local = at.window_size[0] >= 0 || at.window_size[1] >= 0;
    if (a.k->size(1) > rows || ((at.causal || local) && length > rows))
      return Support::No("KV rotary tables cannot cover the appended keys or query positions");
  }
  if (a.alibi_slopes && (a.alibi_slopes->dtype() != DataType::kFloat32 ||
      (a.alibi_slopes->shape() != Tensor::Shape{heads} &&
       a.alibi_slopes->shape() != Tensor::Shape{batch, heads})))
    return Support::No("KV ALiBi slopes must be FP32 per head or batch/head");
  if (a.softmax_lse && (a.softmax_lse->dtype() != DataType::kFloat32 ||
      a.softmax_lse->shape() != Tensor::Shape{batch, heads, length}))
    return Support::No("KV LSE output must be FP32 with shape batch,heads,query_length");
  const auto pointer = [](const std::optional<Tensor> &tensor) -> const Tensor * {
    return tensor ? &*tensor : nullptr;
  };
  const Tensor *reads[] = {&q, pointer(a.k), pointer(a.v), pointer(a.rotary_cos), pointer(a.rotary_sin),
      pointer(a.cache_seqlens), pointer(a.cache_batch_idx), pointer(a.cache_leftpad),
      pointer(a.block_table), pointer(a.alibi_slopes), a.k ? nullptr : &kc, a.k ? nullptr : &vc};
  const Tensor *writes[] = {&a.out, pointer(a.softmax_lse), a.k ? &kc : nullptr, a.k ? &vc : nullptr};
  for (const auto *read : reads) {
    if (!read) continue;
    const auto support = stateful_detail::view(*read, false, require_storage);
    if (!support) return support;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    if (!writes[i]) continue;
    auto support = stateful_detail::view(*writes[i], true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      if (!read) continue;
      support = stateful_detail::relationship(*read, *writes[i], require_storage);
      if (!support) return support;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!writes[j]) continue;
      support = stateful_detail::relationship(*writes[j], *writes[i], require_storage);
      if (!support) return support;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
