#pragma once

#include "../../../common/cuda_style/kv_write/geometry.h"

#include <cstdint>

namespace infini::ops::hygon {

INFINIOPS_INTERNAL void submit_cache_write(void *stream, const cuda_style::KvWriteGeometry &layout,
                                           const void *key, const void *value,
                                           const std::int64_t *slots, void *key_cache,
                                           void *value_cache);

} // namespace infini::ops::hygon
