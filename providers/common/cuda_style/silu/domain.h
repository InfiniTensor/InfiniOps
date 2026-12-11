#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::cuda_style {

inline Support silu_domain(const Tensor &input, const Tensor &out) {
  if (out.numel() && input.data() && input.data() == out.data())
    return Support::No("pinned NVIDIA SiLU requires distinct input and output storage");
  // The pinned kernel computes the global index in 32-bit arithmetic.
  constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA SiLU exceeds the launcher grid limit");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
