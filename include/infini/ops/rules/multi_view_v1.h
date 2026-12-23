#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

#include <initializer_list>
#include <utility>

namespace infini::ops::rules::multi_view_detail {
using Views = std::initializer_list<const Tensor *>;
using Alias = std::pair<const Tensor *, const Tensor *>;

// Validate every descriptor before calling stride-dependent helpers. Each
// mutable buffer appears once in writes, including in-place state updates.
inline Support validate(Views reads, Views writes, bool storage,
                        std::initializer_list<Alias> exact = {}) {
  for (const auto *input : reads) {
    if (!input) continue; // An absent optional input has no storage.
    auto ok = stateful_detail::view(*input, false, storage);
    if (!ok) return ok;
  }
  for (auto slot = writes.begin(); slot != writes.end(); ++slot) {
    const auto *output = *slot;
    auto ok = stateful_detail::view(*output, true, storage);
    if (!ok) return ok;
    // view() already verified rank, strides, writable injectivity, alignment
    // and address arithmetic. Repeating its stride sort per pair is costly.
    if (!output->data() || !output->numel()) continue;
    const auto dst = reinterpret_cast<std::uintptr_t>(output->data());
    std::size_t out_bytes = 0;
    if (!unary_detail::byte_span(*output, out_bytes))
      return Support::No("invalid writable span");
    auto check = [&](const Tensor *other) {
      if (!other->data() || !other->numel()) return Support::Yes();
      const auto src = reinterpret_cast<std::uintptr_t>(other->data());
      std::size_t bytes = 0;
      if (!unary_detail::byte_span(*other, bytes))
        return Support::No("invalid view span");
      if (src >= dst + out_bytes || dst >= src + bytes) return Support::Yes();
      if (src == dst && std::find(exact.begin(), exact.end(), Alias{other, output}) != exact.end() &&
          other->dtype() == output->dtype() && other->shape() == output->shape() &&
          other->strides() == output->strides())
        return Support::Yes();
      return Support::No("unary input and output storage overlap");
    };
    for (const auto *input : reads) {
      if (!input) continue;
      ok = check(input);
      if (!ok) return ok;
    }
    // Two different output slots can point at the very same descriptor.
    for (auto prior = writes.begin(); prior != slot; ++prior) {
      ok = check(*prior);
      if (!ok) return ok;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules::multi_view_detail
