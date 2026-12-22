#pragma once

#include "runtime.h"
#include <algorithm>
#include <iterator>
#include "../../common/decode.h"

namespace infini::ops::cambricon::cnnl::task_topo {
// CNRT TaskTopo qualification is narrower than eager support. Query the
// prepared device before capture, never the default device at registration.
inline bool runtime_matches(const Context &ctx) {
  if (!decode::runtime_matches(ctx)) return false;
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  return major == decode::cnnl_version[0] && minor == decode::cnnl_version[1] &&
         patch == decode::cnnl_version[2];
}

// MLUs certified on the runtime above: packed activation and PHBD paged
// decode. The contract checks rank, strides, aliasing and per-op constraints.
// Only these fixed geometries have been exercised with changing data, KV
// lengths and page IDs. This is a graph qualification set, not eager support.
inline bool decode_batch(const Tensor &x) {
  return x.dtype() == DataType::kBFloat16 && decode::batch(x.size(0));
}

inline bool packed_activation(const Context &ctx, const Tensor &out) {
  return decode_batch(out) && out.size(1) == decode::activation_width && runtime_matches(ctx);
}

inline bool paged_decode(const Context &ctx, const Tensor &q, const Tensor &k,
                         const Tensor &table, int capacity) {
  return decode_batch(q) && q.size(2) == decode::query_heads && k.size(2) == decode::kv_heads &&
         std::find(std::begin(decode::capacities), std::end(decode::capacities), capacity) !=
             std::end(decode::capacities) &&
         table.size(1) * k.size(1) == std::size_t(capacity) && runtime_matches(ctx);
}
} // namespace infini::ops::cambricon::cnnl::task_topo
