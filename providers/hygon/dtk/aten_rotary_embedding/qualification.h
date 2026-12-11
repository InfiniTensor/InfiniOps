#pragma once

#include <infini/ops/contracts/rotary_embedding.h>

#include <limits>

namespace infini::ops::hygon::linked_torch {
inline Support qualify_rotary_embedding(const contracts::RotaryEmbedding::Args &args) {
  if (!args.positions.IsContiguous() || args.cos_sin_cache.stride(1) != 1)
    return Support::No("Hygon ATen RotaryEmbedding requires contiguous positions and cache columns");

  const auto flattened_tokens = [&](const Tensor &tensor) {
    if (tensor.stride(-1) != 1)
      return false;
    if (args.positions.ndim() == 1)
      return true;
    const auto stride = static_cast<Tensor::Size>(tensor.stride(1));
    const auto length = args.positions.size(1);
    return (!stride || length <= std::numeric_limits<Tensor::Size>::max() / stride) &&
           static_cast<Tensor::Size>(tensor.stride(0)) == length * stride;
  };
  if (!flattened_tokens(args.query) || (args.key && !flattened_tokens(*args.key)))
    return Support::No("Hygon ATen RotaryEmbedding requires contiguous heads and uniform token strides");
  return Support::Yes();
}
} // namespace infini::ops::hygon::linked_torch
