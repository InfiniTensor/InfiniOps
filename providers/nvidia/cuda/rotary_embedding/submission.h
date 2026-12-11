#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "../../../common/cuda_style/rotary_embedding/geometry.h"

namespace infini::ops::nvidia_rotary {

INFINIOPS_INTERNAL void submit(cudaStream_t stream, const cuda_style::RotaryGeometry &layout,
                              DataType query_dtype, DataType cache_dtype,
                              const std::int64_t *positions, void *query, void *key,
                              const void *cache);

} // namespace infini::ops::nvidia_rotary
