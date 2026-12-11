#pragma once
#include <infini/ops/runtime.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support triangular_v1(
    const Context &context, const Tensor &input, const Tensor &out, std::int64_t) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned triangular implementation requires NVIDIA");
  if (input.ndim() > 8)
    return Support::No("pinned triangular implementation supports up to rank eight");
  if (out.numel() && (!input.data() || !out.data()))
    return Support::No("pinned triangular preparation requires nonempty storage");
  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t i = 0; i < out.ndim(); ++i)
    if (out.size(i) > 1)
      axes.emplace_back(out.stride(i), out.size(i));
  std::sort(axes.begin(), axes.end());
  std::size_t required = 1;
  for (const auto &[stride, extent] : axes) {
    if (stride < required || stride > std::numeric_limits<std::size_t>::max() / extent)
      return Support::No("pinned triangular output layout exceeds its supported domain");
    required = stride * extent;
  }
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
