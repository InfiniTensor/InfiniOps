#pragma once

#include <infini/ops/runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace infini::ops::movement {

// Keep common ranks in the launch arguments. Larger views retain the provider's
// existing descriptor path. Only the logical index is narrowed, never a stride.
constexpr unsigned inline_copy_max_rank = 8;
struct InlineCopyLayout {
  std::uint32_t shape[inline_copy_max_rank];
  std::size_t src[inline_copy_max_rank], dst[inline_copy_max_rank];
  std::uint32_t rank, count;
};

// Copy V1 has already checked broadcastability, storage spans and overlap.
inline std::optional<InlineCopyLayout> inline_copy_layout(const Tensor &input, const Tensor &out) {
  if (input.ndim() > out.ndim() || out.ndim() > inline_copy_max_rank || !out.numel() ||
      out.numel() > std::numeric_limits<std::uint32_t>::max() ||
      (input.shape() == out.shape() && input.IsContiguous() && out.IsContiguous()))
    return std::nullopt;
  InlineCopyLayout layout{};
  layout.count = static_cast<std::uint32_t>(out.numel());
  const auto pad = out.ndim() - input.ndim();
  for (std::size_t i = 0; i < out.ndim(); ++i) {
    if (out.size(i) == 1) continue;
    const auto d = layout.rank++;
    layout.shape[d] = static_cast<std::uint32_t>(out.size(i));
    layout.dst[d] = out.stride(i);
    if (i >= pad && input.size(i - pad) != 1)
      layout.src[d] = input.stride(i - pad);
  }
  return layout;
}

} // namespace infini::ops::movement
