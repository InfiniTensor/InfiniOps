#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
INFINIOPS_INTERNAL const char *embedding_layout_error(const Tensor &input, const Tensor &weight,
                                                       const Tensor &out, bool max_norm);
INFINIOPS_INTERNAL void submit_embedding(const Tensor &input, const Tensor &weight, const Tensor &out,
                                          std::size_t num_indices, std::size_t vocab_size,
                                          std::size_t embedding_dim);
} // namespace infini::ops::cpu
