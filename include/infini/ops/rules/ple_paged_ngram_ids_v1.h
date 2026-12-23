#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support ple_paged_ngram_ids(const Context &, const Args &a, const Attrs &c,
                            bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &ids = a.ids;
  const auto &history = a.history;
  const auto &state_indices = a.state_indices;
  const auto &multipliers = a.multipliers;
  const auto &vocab_sizes = a.vocab_sizes;
  const auto &vocab_offsets = a.vocab_offsets;
  const auto &out = a.out;
  auto valid = row_views::validate({&ids, &history, &state_indices, &multipliers, &vocab_sizes, &vocab_offsets}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&ids, &history, &state_indices, &multipliers, &vocab_sizes, &vocab_offsets, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (c.ngram_size < 2 || c.sequence <= 0 || c.heads_per_ngram <= 0 ||
      c.heads_per_ngram > INT64_MAX / (c.ngram_size - 1))
    return Support::No("invalid ngram size, sequence or head count");
  const auto heads = size_t((c.ngram_size - 1) * c.heads_per_ngram);
  if (!same_dtype(DataType::kInt64, {&ids,&history,&multipliers,&vocab_sizes,&vocab_offsets,&out}) ||
      ids.ndim() != 1 || ids.numel() % c.sequence || !indices(state_indices, ids.numel() / c.sequence) ||
      history.ndim() != 2 || history.size(1) != size_t(c.ngram_size - 1) ||
      multipliers.numel() < size_t(c.ngram_size) || vocab_sizes.numel() != heads ||
      vocab_offsets.numel() != heads || out.ndim() != 2 ||
      out.size(0) != ids.numel() || out.size(1) != heads)
    return Support::No("invalid ngram history, vocabulary, indices or output");
  return Support::Yes();
}
} // namespace infini::ops::rules
