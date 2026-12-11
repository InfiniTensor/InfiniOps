#pragma once

#include <infini/ops/runtime.h>

#include <limits>
#include <optional>

namespace infini::ops::cuda_style {

inline Support packed_rotary_domain(const Tensor &positions, const Tensor &query,
                                    const std::optional<Tensor> &key,
                                    const Tensor &cache) {
  if (!positions.IsContiguous() || cache.stride(1) != 1)
    return Support::No("pinned packed rotary requires contiguous positions and cache columns");
  const auto tokens = positions.numel();
  if (tokens > static_cast<Tensor::Size>(std::numeric_limits<int>::max()))
    return Support::No("pinned packed rotary token count exceeds its CUDA grid limit");
  const auto valid_token_layout = [&](const Tensor &tensor) {
    if (tensor.stride(-1) != 1)
      return false;
    if (positions.ndim() == 2) {
      const auto stride = static_cast<Tensor::Size>(tensor.stride(1));
      if ((stride && positions.size(1) > std::numeric_limits<Tensor::Size>::max() / stride) ||
          static_cast<Tensor::Size>(tensor.stride(0)) != positions.size(1) * stride)
        return false;
    }
    return !tokens || tensor.data();
  };
  if (!valid_token_layout(query) || (key && !valid_token_layout(*key)) ||
      (tokens && (!positions.data() || (cache.size(1) && !cache.data()))))
    return Support::No("pinned packed rotary requires valid uniformly strided token storage");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
