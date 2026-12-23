#pragma once
#include <infini/ops/runtime.h>
#include "../../../../providers/common/cuda_style/mrope/domain.h"
#include "../../../../providers/common/cuda_style/rotary_embedding/domain.h"

#include <limits>
#include <optional>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support mrope_v1(
    const Context &context, const Tensor &q, const Tensor &k, const Tensor &cos,
    const Tensor &sin, const Tensor &p, const Tensor &qo, const Tensor &ko,
    int, int rot, int, int, int, bool) {
  return cuda_style::mrope_domain(context, q, k, cos, sin, p, qo, ko, rot);
}

INFINIOPS_INTERNAL inline Support rotary_embedding_v1(
    const Context &context, const Tensor &positions, const Tensor &query,
    const std::optional<Tensor> &key, const Tensor &cache,
    std::int64_t, bool, std::int64_t, bool) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned packed rotary requires NVIDIA, contiguous positions and cache columns");
  return cuda_style::packed_rotary_domain(positions, query, key, cache);
}

INFINIOPS_INTERNAL inline Support separate_table_rope_v1(
    const Context &context, const Tensor &input, const Tensor &positions,
    const Tensor &sine, const Tensor &cosine, const Tensor &out, bool) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No("pinned CPU RoPE requires device 0 and null stream");
  } else if (context.device.type() != Device::Type::kNvidia) {
    return Support::No("pinned separate-table RoPE device is unavailable");
  }
  if (out.numel() && (!input.data() || !positions.data() || !sine.data() ||
                      !cosine.data() || !out.data()))
    return Support::No("pinned separate-table RoPE preparation requires storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
