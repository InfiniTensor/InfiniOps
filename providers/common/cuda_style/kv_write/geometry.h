#pragma once

#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include <limits>

namespace infini::ops::cuda_style {
struct KvWriteGeometry {
  DataType dtype;
  std::size_t tokens, heads, width, block;
  std::ptrdiff_t key_token, value_token, key_head, value_head;
  std::ptrdiff_t key_cache_block, value_cache_block, key_cache_page, value_cache_page;
  std::ptrdiff_t key_cache_head, value_cache_head;
};

inline bool packed_kv_write_layout(const contracts::ReshapeAndCacheFlash::Args &args) {
  return args.slot_mapping.stride(0) == 1 && args.key.stride(2) == 1 &&
         args.value.stride(2) == 1 && args.key_cache.stride(3) == 1 &&
         args.value_cache.stride(3) == 1;
}

inline bool bounded_kv_write_grid(const contracts::ReshapeAndCacheFlash::Args &args) {
  return args.slot_mapping.size(0) <= 65535 &&
         args.key.size(1) <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

inline KvWriteGeometry kv_write_geometry(const contracts::ReshapeAndCacheFlash::Args &args) {
  return {args.key.dtype(), args.slot_mapping.size(0), args.key.size(1), args.key.size(2),
          args.key_cache.size(1), args.key.stride(0), args.value.stride(0),
          args.key.stride(1), args.value.stride(1), args.key_cache.stride(0),
          args.value_cache.stride(0), args.key_cache.stride(1), args.value_cache.stride(1),
          args.key_cache.stride(2), args.value_cache.stride(2)};
}
} // namespace infini::ops::cuda_style
