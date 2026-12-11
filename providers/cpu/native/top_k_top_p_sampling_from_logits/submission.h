#pragma once

#include <infini/ops/runtime.h>
#include <cstdint>
#include <optional>

namespace infini::ops::cpu {
struct SamplingLayout {
  Tensor::Size batch_size, vocab_size;
};

// Preserve the fixed CPU algorithm, including its per-invocation RNG policy.
INFINIOPS_INTERNAL void submit_frozen_sampling(
    SamplingLayout layout, const Tensor &logits, const Tensor &top_k,
    const Tensor &top_p, std::optional<std::int64_t> seed,
    std::optional<std::int64_t> offset, const Tensor &out);
} // namespace infini::ops::cpu
