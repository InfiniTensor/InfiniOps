#pragma once

#include <infini/ops/runtime.h>

#include <limits>

namespace infini::ops::cuda_style {

INFINIOPS_INTERNAL inline Support mrope_domain(
    const Context &context, const Tensor &q, const Tensor &k, const Tensor &cos,
    const Tensor &sin, const Tensor &p, const Tensor &qo, const Tensor &ko,
    int rot) {
  if (context.device.type() != Device::Type::kNvidia ||
      q.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("pinned MRoPE requires NVIDIA and a token count within its grid limit");
  for (const auto *tensor : {&q, &k, &qo, &ko})
    if (tensor->stride(1) != 1 || (tensor->numel() && !tensor->data()))
      return Support::No("pinned MRoPE requires contiguous head coordinates and storage");
  for (const auto *table : {&cos, &sin})
    if (table->stride(1) != 1 || (q.size(0) && rot && !table->data()))
      return Support::No("pinned MRoPE requires contiguous angle columns and storage");
  if (q.size(0) && rot && !p.data())
    return Support::No("pinned MRoPE requires position storage");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
