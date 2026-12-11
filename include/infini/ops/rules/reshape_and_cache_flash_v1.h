#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support reshape_and_cache_flash(const Context &, const Args &args, const Attrs &,
                                bool require_storage, bool) {
  static_assert(Version == 1, "unsupported KV write rule version");
  const auto &key = args.key, &value = args.value, &slots = args.slot_mapping,
             &kc = args.key_cache, &vc = args.value_cache;
  if (key.ndim() != 3 || value.shape() != key.shape() || slots.ndim() != 1 ||
      kc.ndim() != 4 || vc.shape() != kc.shape())
    return Support::No("KV write requires matching token tensors and rank-four caches");
  if (!key.size(1) || !key.size(2) || !kc.size(1) ||
      slots.size(0) > key.size(0) || kc.size(2) != key.size(1) || kc.size(3) != key.size(2))
    return Support::No("KV write head dimensions, slots or cache dimensions do not match");
  const auto dtype = key.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
       dtype != DataType::kFloat32) || value.dtype() != dtype || kc.dtype() != dtype ||
      vc.dtype() != dtype || slots.dtype() != DataType::kInt64)
    return Support::No("KV write requires common floating precision and int64 slots");
  if (kc.size(0) > std::size_t(std::numeric_limits<int64_t>::max()) / kc.size(1))
    return Support::No("KV slot capacity exceeds signed int64 indexing");
  const Tensor *reads[] = {&key, &value, &slots};
  const Tensor *writes[] = {&kc, &vc};
  for (const auto *read : reads) {
    const auto result = stateful_detail::view(*read, false, require_storage);
    if (!result) return result;
  }
  for (const auto *write : writes) {
    auto result = stateful_detail::view(*write, true, require_storage);
    if (!result) return result;
    for (const auto *read : reads) {
      result = stateful_detail::relationship(*read, *write, require_storage);
      if (!result) return result;
    }
  }
  return stateful_detail::relationship(kc, vc, require_storage);
}
} // namespace infini::ops::rules
