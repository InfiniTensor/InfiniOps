#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::cuda_style {

inline Support fill_domain(const Tensor &out) {
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA Fill exceeds the kernel index range");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
