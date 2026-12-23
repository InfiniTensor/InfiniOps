#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support ple_embedding_lookup(const Context &, const Args &a, const Attrs &c,
                             bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &ids = a.ids;
  const auto &shards = a.shards;
  const auto &out = a.out;
  auto valid = row_views::validate({&ids}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&ids, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (ids.ndim() != 2 || ids.dtype() != DataType::kInt64 || !ids.size(1) ||
      c.first_shard < 0 || c.rows_per_shard <= 0 || shards.empty() ||
      out.ndim() != 2 || out.size(0) != ids.size(0) || !out.size(1) ||
      out.size(1) % ids.size(1) || out.dtype() == DataType::kInt64)
    return Support::No("invalid embedding indices, shard range or output layout");
  for (const auto &shard : shards) {
    auto valid = stateful_detail::view(shard, false, storage);
    if (!valid) return valid;
    if (shard.ndim() != 2 || shard.size(0) != size_t(c.rows_per_shard) ||
        shard.size(1) != out.size(1) / ids.size(1) || shard.dtype() != out.dtype() ||
        !shard.IsContiguous())
      return Support::No("invalid local embedding shard geometry or dtype");
    valid = stateful_detail::relationship(shard, out, storage);
    if (!valid) return valid;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
