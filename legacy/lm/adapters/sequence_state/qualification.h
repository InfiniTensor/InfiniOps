#pragma once
#include <infini/ops/runtime.h>
#include <infini/ops/rules/stateful_views_v1.h>
#include <limits>
#if defined(WITH_NVIDIA) && WITH_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support state_nvidia_owner_v1(const Context &ctx, std::size_t threads) {
#if defined(WITH_NVIDIA) && WITH_NVIDIA
  int current = -1;
  cudaDeviceProp property{};
  if (ctx.device.type() != Device::Type::kNvidia || cudaGetDevice(&current) != cudaSuccess ||
      current != ctx.device.index() || cudaGetDeviceProperties(&property, current) != cudaSuccess ||
      property.maxThreadsPerBlock < static_cast<int>(threads))
    return Support::No("pinned state provider requires the owning NVIDIA device and native block capability");
  return Support::Yes();
#else
  (void)ctx; (void)threads;
  return Support::No("NVIDIA state provider is not built");
#endif
}
INFINIOPS_INTERNAL inline bool state_index_contiguous_v1(const std::optional<Tensor> &v) {
  return !v || v->IsContiguous();
}
INFINIOPS_INTERNAL inline std::size_t state_chunk_size_v1(int64_t value) {
  // The public contract checked positivity and size_t range before projection.
  return static_cast<std::size_t>(value);
}
INFINIOPS_INTERNAL inline Support causal_conv1d_v1(const Context &ctx, const Tensor &input,
    const Tensor &weight, const Tensor &, const std::optional<Tensor> &,
    const std::optional<Tensor> &cu, const std::optional<Tensor> &read,
    const std::optional<Tensor> &write, const Tensor &, const std::optional<Tensor> &) {
  const auto requests = cu ? cu->size(0) - 1 : input.size(0);
  if (ctx.device.type() != Device::Type::kNvidia || weight.size(2) != 4 ||
      input.size(1) > std::size_t(std::numeric_limits<int64_t>::max() - 3) ||
      requests >= std::size_t(std::numeric_limits<int>::max()) || input.size(2) > 65535 ||
      !state_index_contiguous_v1(cu) || !state_index_contiguous_v1(read) || !state_index_contiguous_v1(write))
    return Support::No("pinned causal convolution requires NVIDIA K4, contiguous indices and bounded history/grid");
  return state_nvidia_owner_v1(ctx, 1);
}
INFINIOPS_INTERNAL inline Support delta_layout_v1(const Context &ctx, const Tensor &q,
    const Tensor &k, const Tensor &v, const Tensor &out, std::size_t requests,
    const std::optional<Tensor> &read, const std::optional<Tensor> &write) {
  if (ctx.device.type() != Device::Type::kNvidia ||
      (q.size(3) != 64 && q.size(3) != 128) || v.size(3) != q.size(3) ||
      q.stride(3) != 1 || k.stride(3) != 1 || v.stride(3) != 1 || out.stride(3) != 1 ||
      requests >= std::size_t(std::numeric_limits<int>::max()) || v.size(2) > 65535 ||
      q.size(2) > std::size_t(std::numeric_limits<int>::max()) ||
      !state_index_contiguous_v1(read) || !state_index_contiguous_v1(write))
    return Support::No("pinned gated delta requires NVIDIA equal D64/128, contiguous inner data/indices and a bounded grid");
  return Support::Yes();
}
// Both legacy CUDA implementations index the last axis directly.
INFINIOPS_INTERNAL inline bool valid_recurrent_decode_layout(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &, const Tensor &, const Tensor &,
    const std::optional<Tensor> &read, const std::optional<Tensor> &write, const Tensor &out,
    const std::optional<Tensor> &, bool) {
  if (q.device().type() != Device::Type::kNvidia) return true;
  for (const auto *t : {&q, &k, &v, &out})
    if (t->ndim() != 4 || t->strides().size() != 4 ||
        (t->numel() && t->stride(3) != 1)) return false;
  for (const auto *t : {&read, &write})
    if (*t && ((*t)->ndim() != 1 || (*t)->strides().size() != 1 || !(*t)->IsContiguous()))
      return false;
  return true;
}
INFINIOPS_INTERNAL inline Support recurrent_gated_delta_rule_v1(const Context &ctx,
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &, const Tensor &, const Tensor &,
    const std::optional<Tensor> &read, const std::optional<Tensor> &write, const Tensor &out,
    const std::optional<Tensor> &, bool) {
  if (q.size(1) != 1) return Support::No("pinned recurrent gated delta requires one token");
  auto support = delta_layout_v1(ctx, q, k, v, out, q.size(0), read, write);
  return support ? state_nvidia_owner_v1(ctx, 256) : support;
}
INFINIOPS_INTERNAL inline Support chunk_gated_delta_rule_v1(const Context &ctx,
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &, const Tensor &, const Tensor &,
    const std::optional<Tensor> &cu, const std::optional<Tensor> &read,
    const std::optional<Tensor> &write, const Tensor &out, const std::optional<Tensor> &, bool, int64_t) {
  const auto requests = cu ? cu->size(0) - 1 : q.size(0);
  auto support = delta_layout_v1(ctx, q, k, v, out, requests, read, write);
  if (!support) return support;
  const auto dimension = q.size(3), heads = v.size(2), maximum = std::numeric_limits<std::size_t>::max();
  const auto per_head = dimension * dimension * sizeof(float);
  if (!state_index_contiguous_v1(cu) || requests > maximum / heads ||
      requests * heads > maximum / per_head ||
      requests * heads * per_head / sizeof(float) > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))
    return Support::No("pinned chunk gated delta indices or FP32 workspace exceed supported bounds");
  // Query without constructing a kernel or allocating scratch. The original
  // constructor/execution retain their own owner/capability checks as well.
  return state_nvidia_owner_v1(ctx, dimension);
}
INFINIOPS_INTERNAL inline Support fused_gated_delta_net_gating_v1(
    const Context &context, const Tensor &, const Tensor &a, const Tensor &, const Tensor &,
    const Tensor &, const Tensor &, float, float) {
  std::size_t count = 0;
  if (context.device.type() != Device::Type::kNvidia ||
      !rules::unary_detail::element_count(a, count) ||
      count / 256 + (count % 256 != 0) > std::numeric_limits<unsigned int>::max())
    return Support::No("pinned delta gating requires NVIDIA and a bounded CUDA grid");
  // The native provider also verifies the caller's current device on both
  // construction and execution. No constructor is run by this query.
  return Support::Yes();
}
INFINIOPS_INTERNAL inline Support mamba_selective_scan_v1(
    const Context &context, const Tensor &, const Tensor &, const Tensor &, const Tensor &,
    const Tensor &, const Tensor &, const Tensor &, const Tensor &, const Tensor &, const Tensor &) {
  // Native supports() preserves the pinned monotone writable layout, ptrdiff
  // bounds and mixed-parameter precision domain without constructing a plan.
  return context.device.type() == Device::Type::kNvidia ? Support::Yes()
      : Support::No("pinned Mamba scan requires NVIDIA");
}
} // namespace infini::ops::compat::native_qualification
