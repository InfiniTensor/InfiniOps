#pragma once

#include <cnrt.h>
#include <cstdint>

namespace infini::ops {
template <class T, class OutputIndex>
void TopKTopPSamplingFromLogitsUnion(
    cnrtQueue_t queue, int core_per_cluster, int cluster_count, const T *logits,
    const std::int32_t *top_k, const float *top_p, const std::int32_t *row_indices,
    bool has_indices, bool joint, OutputIndex *out, std::int32_t batch_size,
    std::int32_t vocab_size, std::uint32_t seed, std::uint32_t offset);
} // namespace infini::ops
