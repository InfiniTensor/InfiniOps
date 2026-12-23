#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <initializer_list>
#include <stdexcept>

namespace infini::ops::cambricon::cnnl {
// The caller owns scratch until all work on the supplied stream completes,
// including submissions that fail after enqueueing a preceding kernel.
inline void check_workspace(const Context &ctx, std::size_t bytes,
                            std::initializer_list<const Tensor *> tensors) {
  if (!bytes) return;
  constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
  constexpr auto alignment = 256;
  const auto start = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  if (!start || start % alignment || bytes > limit - start ||
      bytes > ctx.workspace_size_in_bytes)
    throw std::invalid_argument("CNNL requires a complete aligned workspace");
  for (const auto *tensor : tensors) {
    if (!tensor || !tensor->numel()) continue;
    const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
    std::size_t span = 0;
    if (!address || !rules::unary_detail::byte_span(*tensor, span) || span > limit - address ||
        (address < start + bytes && start < address + span))
      throw std::invalid_argument("CNNL requires workspace disjoint from all tensors");
  }
}
} // namespace infini::ops::cambricon::cnnl
