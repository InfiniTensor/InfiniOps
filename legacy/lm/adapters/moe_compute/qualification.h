#pragma once
#include <infini/ops/runtime.h>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline std::size_t deepseek_intermediate_v1(const std::vector<Tensor> &gate) {
  return gate.empty() ? 0 : gate.front().size(0);
}
INFINIOPS_INTERNAL inline std::size_t deepseek_experts_v1(const std::vector<Tensor> &gate) {
  return gate.size();
}
INFINIOPS_INTERNAL inline Support deepseek_moe_v1(const Context &context,
    const Tensor &, const Tensor &, const Tensor &, const Tensor &,
    const std::vector<Tensor> &, const std::vector<Tensor> &, const std::vector<Tensor> &) {
  // Native supports() retains contiguous storage, int32 products and BF16
  // cuBLAS alignment. Public counts are inferred, not redundant attributes.
  return context.device.type() == Device::Type::kNvidia ? Support::Yes()
      : Support::No("pinned routed MoE requires NVIDIA");
}
INFINIOPS_INTERNAL inline std::size_t moe_size_v1(int64_t value) {
  if (value < 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("MoE count is outside the native size_t domain");
  return static_cast<std::size_t>(value);
}
INFINIOPS_INTERNAL inline Support moe_fused_gate_v1(
    const Context &context, const Tensor &, const Tensor &, const Tensor &,
    const Tensor &, int64_t, int64_t, int64_t, float, bool) {
  // The pinned native supports() additionally checks power-of-two groups,
  // per-group width, contiguous storage, nonaliasing and int32 launch bounds.
  return context.device.type() == Device::Type::kNvidia ? Support::Yes()
      : Support::No("pinned grouped MoE gate requires NVIDIA");
}
INFINIOPS_INTERNAL inline Support moe_fused_dense_v1(
    const Context &context, const Tensor &, const Tensor &, const Tensor &,
    const Tensor &, const Tensor &, const Tensor &, const Tensor &, const Tensor &,
    const Tensor &, const std::optional<Tensor> &, const std::optional<Tensor> &, int64_t) {
  // Native supports() owns CUTLASS alignment, capacity and launch limits.
  return context.device.type() == Device::Type::kNvidia ? Support::Yes()
      : Support::No("pinned fused MoE dense requires NVIDIA");
}
} // namespace infini::ops::compat::native_qualification
