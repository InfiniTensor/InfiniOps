#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::cambricon::cache {
struct Geometry {
  DataType dtype;
  std::size_t tokens, heads, width, block;
  std::ptrdiff_t key_token, value_token, key_head, value_head;
  std::ptrdiff_t key_cache_block, value_cache_block, key_cache_page, value_cache_page;
  std::ptrdiff_t key_cache_head, value_cache_head;
};

struct LaunchConfig {
  int cores = 0, clusters = 0;
};

template <bool Strict> LaunchConfig prepare(Device device) {
  LaunchConfig config;
  [[maybe_unused]] const auto clusters =
      cnrtDeviceGetAttribute(&config.clusters, cnrtAttrClusterCount, device.index());
  [[maybe_unused]] const auto cores =
      cnrtDeviceGetAttribute(&config.cores, cnrtAttrMcorePerCluster, device.index());
  if constexpr (Strict)
    if (clusters != cnrtSuccess || cores != cnrtSuccess)
      throw std::runtime_error("Cambricon KV write could not query launch configuration");
  return config;
}

template <bool Strict>
void submit(const Geometry &g, const LaunchConfig &config, void *stream,
            const void *key, const void *value, const void *slots,
            void *key_cache, void *value_cache) {
  if (!g.tokens)
    return;
  const auto queue = static_cast<cnrtQueue_t>(stream);
  const auto launch = [&](auto dtype) {
    using T = std::remove_pointer_t<decltype(dtype)>;
    ReshapeAndCacheFlashUnion<T>(
        config.cores, config.clusters, queue, key, value, slots, key_cache, value_cache,
        g.tokens, g.heads, g.width, g.block, g.key_token, g.value_token, g.key_head, g.value_head,
        g.key_cache_block, g.value_cache_block, g.key_cache_page, g.value_cache_page,
        g.key_cache_head, g.value_cache_head);
  };
  switch (g.dtype) {
  case DataType::kFloat16: return launch(static_cast<infini::rt::Float16 *>(nullptr));
  case DataType::kBFloat16: return launch(static_cast<infini::rt::BFloat16 *>(nullptr));
  case DataType::kFloat32: return launch(static_cast<float *>(nullptr));
  default:
    if constexpr (Strict) {
      throw std::invalid_argument("Cambricon KV write dtype is unsupported");
    } else {
      std::cerr << "dispatch error (void): value " << static_cast<int>(g.dtype)
                << " not supported in the context: CambriconReshapeAndCacheFlash::operator()\n";
      std::abort();
    }
  }
}
} // namespace infini::ops::cambricon::cache
