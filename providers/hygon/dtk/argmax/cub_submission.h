#pragma once

#include <infini/ops/runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::hygon {

INFINIOPS_INTERNAL std::size_t cub_argmax_workspace_bytes(DataType dtype, std::size_t elements);
INFINIOPS_INTERNAL void submit_cub_argmax(void *stream, DataType dtype, const void *input,
                                         std::size_t elements, std::int64_t *out,
                                         void *workspace, std::size_t workspace_bytes);

} // namespace infini::ops::hygon
