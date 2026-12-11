#pragma once

#include <infini/ops/runtime.h>

#include "../../../common/cuda_style/rotary_embedding/geometry.h"

namespace infini::ops::metax {

INFINIOPS_INTERNAL void submit_rotary_embedding(
    void *stream, const cuda_style::RotaryGeometry &geometry, DataType query_type,
    DataType cache_type, const std::int64_t *positions, void *query, void *key,
    const void *cache);

} // namespace infini::ops::metax
