#pragma once
#include <infini/ops/runtime.h>
#include <limits>
#include <optional>
#if defined(WITH_NVIDIA) && WITH_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline std::string sampling_filter_order_v1(bool top_k_first) {
  return top_k_first ? "top_k_first" : "joint";
}
INFINIOPS_INTERNAL inline bool sampling_check_nan_v1(const Tensor &) { return false; }

INFINIOPS_INTERNAL inline Support sampling_v1(const Context &ctx, const Tensor &logits,
    const Tensor &, const Tensor &, const Tensor &out, const std::optional<Tensor> &indices,
    bool, bool) {
  const auto limit = std::size_t(std::numeric_limits<int32_t>::max());
  if (ctx.device.type() != Device::Type::kNvidia || !logits.IsContiguous() ||
      !out.IsContiguous() || (indices && !indices->IsContiguous()) ||
      logits.dtype() == DataType::kFloat64 || logits.size(1) > limit || out.size(0) > limit ||
      (out.size(0) && !logits.size(0)))
    return Support::No("pinned FlashInfer sampling requires contiguous NVIDIA data, bounded dimensions and A16/F32 logits");
  // Reserve rounding slack for every 256-byte region, both FP32 matrices,
  // the four per-row control regions, and the pinned scratch allocation.
  constexpr std::size_t overhead = 1024 * 1024 + 8 * 255;
  constexpr std::size_t row_controls = sizeof(int64_t) * 2 + sizeof(float) + sizeof(uint8_t);
  const auto rows = out.size(0), vocab = logits.size(1);
  const auto budget = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) - overhead;
  if (rows > budget / row_controls ||
      (rows && vocab > (budget - rows * row_controls) / rows / (2 * sizeof(float))))
    return Support::No("sampling workspace size overflows the native address range");
  if (ctx.workspace && reinterpret_cast<std::uintptr_t>(ctx.workspace) % 256)
    return Support::No("pinned FlashInfer sampling workspace must be 256-byte aligned");
#if defined(WITH_NVIDIA) && WITH_NVIDIA
  int count = 0;
  if (ctx.device.index() < 0 || cudaGetDeviceCount(&count) != cudaSuccess || ctx.device.index() >= count)
    return Support::No("sampling requires an existing NVIDIA device");
  return Support::Yes();
#else
  return Support::No("NVIDIA sampling provider is not built");
#endif
}
} // namespace infini::ops::compat::native_qualification
