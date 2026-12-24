#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace infini::ops::provider_detail {
inline void check_workspace(const Context &ctx, std::size_t bytes, std::size_t alignment,
                            std::initializer_list<const Tensor *> operands) {
  if (!bytes) return;
  const auto start = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
  if (!alignment || !start || start % alignment || bytes > ctx.workspace_size_in_bytes || bytes > limit - start)
    throw std::invalid_argument("incomplete or misaligned workspace");
  for (const auto *tensor : operands) {
    if (!tensor) continue;
    std::size_t span = 0;
    const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
    if (!address || !detail::has_matching_strides(*tensor) ||
        !rules::unary_detail::byte_span(*tensor, span) || span > limit - address ||
        (address < start + bytes && start < address + span))
      throw std::invalid_argument("workspace must be disjoint from tensor storage");
  }
}
} // namespace infini::ops::provider_detail
