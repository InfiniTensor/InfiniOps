#pragma once

#include <infini/ops/detail/device_properties.h>
#include <cmath>
#include <cstring>

namespace infini::ops::metax::kv_graph {

// MACA 3.5.3 with mcFlashAttn 2.0. A page is reserved outside each
// qualified cache. The length and page IDs remain device inputs at replay.
inline bool qualified(const Context &ctx,
                      const contracts::FlashAttnWithKvcache::Args &a,
                      const contracts::FlashAttnWithKvcache::Attrs &attrs) {
  constexpr int page_size = 16;
  constexpr int head_dim = 128;
  constexpr int query_heads = 40, kv_heads = 8;
  constexpr int max_batch = 4;
  const auto columns = a.block_table->size(1);
  const float scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  if (MCFLASHATTN_VERSION != 20000 || attrs.causal ||
      (columns != 128 && columns != 1024) ||
      attrs.logical_kv_upper_bound != static_cast<int64_t>(columns * page_size) ||
      a.k_cache.size(0) != columns + 1 || float(attrs.softmax_scale.value_or(scale)) != scale ||
      a.q.dtype() != DataType::kBFloat16 || !a.q.size(0) || a.q.size(0) > max_batch ||
      a.q.size(2) != query_heads || a.q.size(3) != head_dim || a.k_cache.size(1) != page_size ||
      a.k_cache.size(2) != kv_heads || !a.q.IsContiguous() || !a.out.IsContiguous() ||
      !a.k_cache.IsContiguous() || !a.v_cache.IsContiguous() || !primary_stream(ctx))
    return false;
  device_properties::DeviceName<mcDeviceProp_t> prop{};
  int version = 0;
  return mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         device_properties::read(prop, static_cast<int>(ctx.device.index()), mcGetDeviceProperties, mcSuccess) &&
         std::strcmp(prop.name, "MetaX C500") == 0;
}
} // namespace infini::ops::metax::kv_graph
