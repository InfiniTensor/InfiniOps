#pragma once

#include <infini/ops/contracts/topk_softmax.h>

#include <cstdint>
#include <limits>

namespace infini::ops::hygon {
inline constexpr unsigned topk_softmax_block_size = 256;

inline Support qualify_topk_softmax_layout(const contracts::TopkSoftmax::Args &args) {
  constexpr auto limit = std::size_t{std::numeric_limits<std::int32_t>::max()};
  const auto tokens = args.input.size(0);
  const auto experts = args.input.size(1);
  if (tokens > 65535 || experts > limit - topk_softmax_block_size ||
      (tokens && args.weights.size(1) > limit / tokens))
    return Support::No("Hygon TopkSoftmax exceeds the kernel index range");
  for (const auto *tensor : {&args.input, &args.weights, &args.indices,
                            &args.token_indices, args.bias ? &*args.bias : nullptr,
                            args.padding ? &*args.padding : nullptr})
    if (tensor && !tensor->IsContiguous())
      return Support::No("Hygon TopkSoftmax requires contiguous storage");
  return Support::Yes();
}
} // namespace infini::ops::hygon
