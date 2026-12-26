#pragma once
#include "../launch.h"
#include "../../../common/stream_binding.h"
#include <infini/ops/online.h>
#include <cstdint>

namespace infini::ops::ascend::layer_norm_rows {
using Binding = cann91::Binding;

// The common v1 contracts check rank, contiguous layout, FP32 stats, dtype,
// epsilon or gradient masks and disjoint writes. Bound the stripe length
// independently of numel(), including metadata-only preparation.
inline Support supported(const Context &ctx, const Tensor &input) {
  std::size_t rows = 1;
  for (std::size_t i = 0; i + 1 < input.ndim(); ++i) {
    if (!input.size(i) || input.size(i) > 8192 / rows)
      return Support::No("LayerNorm rows requires 1..8192 rows");
    rows *= input.size(i);
  }
  if (!input.size(-1) || input.size(-1) > 2048)
    return Support::No("LayerNorm rows requires width 1..2048");

  // Device equality alone does not prove stream ownership on this runtime.
  std::int32_t major = 0, minor = 0, patch = 0;
  std::uint32_t ignored = 0;
  aclmdlRICaptureStatus state{};
  aclmdlRI graph = nullptr;
  if (!Binding::current(ctx).owner ||
      aclrtGetVersion(&major, &minor, &patch) != ACL_SUCCESS ||
      major != 1 || minor != 17 || patch != 0 ||
      aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
      aclmdlRICaptureGetInfo(ctx.stream, &state, &graph) != ACL_SUCCESS ||
      state != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    return Support::No("LayerNorm rows requires a local eager Ascend910B2C stream on RT 1.17.0");
  return Support::Yes();
}

template<class Op>
struct RowPlan : sdk::Implementation<Op> {
  explicit RowPlan(const Context &ctx) : owner_(Binding::require(ctx).owner) {}

  // Plans hold no addresses or stream state. An ordered stream change
  // remains valid within the original context.
  Support binding_support(const Context &) const override {
    aclrtContext current = nullptr;
    return aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == owner_
        ? Support::Yes() : Support::No("LayerNorm rows context changed");
  }

private:
  const aclrtContext owner_;
};
} // namespace infini::ops::ascend::layer_norm_rows
