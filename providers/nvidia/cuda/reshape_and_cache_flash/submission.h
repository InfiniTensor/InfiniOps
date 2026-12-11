#pragma once

#include "../../../common/cuda_style/kv_write/geometry.h"
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_kv_write {

using Geometry = cuda_style::KvWriteGeometry;

INFINIOPS_INTERNAL void submit(cudaStream_t stream, const Geometry &layout,
                              const void *key, const void *value, const std::int64_t *slots,
                              void *key_cache, void *value_cache);

} // namespace infini::ops::nvidia_kv_write
