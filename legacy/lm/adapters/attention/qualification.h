#pragma once
#include <infini/ops/runtime.h>
#include <limits>
#include <string>
#include <cmath>
#include <optional>
#include <vector>
#include "base/flash_attn_with_kvcache.h"

namespace infini::ops::compat::native_qualification {
// The pinned auto-mode launcher ignores scale storage. Keep these historical
// metadata arguments private and owned by the generated invocation tuple.
INFINIOPS_INTERNAL inline Tensor cache_auto_scale_v1(const Tensor &key) {
  return Tensor(nullptr, {1}, DataType::kFloat32, key.device());
}
INFINIOPS_INTERNAL inline std::string cache_auto_mode_v1(const Tensor &) {
  return "auto";
}
INFINIOPS_INTERNAL inline double attention_zero_v1(const Tensor &) { return 0.0; }
INFINIOPS_INTERNAL inline bool attention_false_v1(const Tensor &) { return false; }
INFINIOPS_INTERNAL inline bool attention_has_lse_v1(const std::optional<Tensor> &lse) {
  return lse.has_value();
}
INFINIOPS_INTERNAL inline FlashAttnWithKvcacheConfig attention_kv_config_v1(int64_t bound) {
  return FlashAttnWithKvcacheConfig(bound);
}
INFINIOPS_INTERNAL inline Support flash_attn_with_kvcache_v1(
    const Context &context, const Tensor &, const Tensor &, const Tensor &, const Tensor &,
    const std::optional<Tensor> &, const std::optional<Tensor> &, const std::optional<Tensor> &,
    const std::optional<Tensor> &, const std::optional<Tensor> &, const std::optional<Tensor> &,
    const std::optional<Tensor> &, const std::optional<Tensor> &, const std::optional<Tensor> &,
    const std::optional<Tensor> &, int64_t, std::optional<double> scale, bool,
    const std::vector<int64_t> &, double, bool, int64_t) {
  // CheckNativeSupport preserves the frozen CUDA, read-only, layout, graph,
  // split-count and bound domain. Public append semantics grant no capability.
  if (context.device.type() != Device::Type::kNvidia ||
      (scale && std::abs(*scale) > std::numeric_limits<float>::max()))
    return Support::No("pinned KV attention requires NVIDIA and an FP32-representable scale");
  return Support::Yes();
}
INFINIOPS_INTERNAL inline std::optional<Tensor> attention_empty_mask_v1(
    const Tensor &q, const std::optional<Tensor> &lse) {
  if (!lse) return std::nullopt;
  return Tensor(nullptr, {0}, q.dtype(), q.device());
}
INFINIOPS_INTERNAL inline Support flash_attn_varlen_func_v1(
    const Context &context, const Tensor &, const Tensor &, const Tensor &, const Tensor &,
    const Tensor &, const Tensor &, const std::optional<Tensor> &, const std::optional<Tensor> &,
    const std::optional<Tensor> &, int64_t, int64_t, std::optional<double> scale, bool,
    const std::vector<int64_t> &) {
  // Native supports() owns SM80, width-bin, vector alignment, page-size,
  // optional-output, layout and inference-window qualification. No plan or
  // scratch is constructed by this query.
  if (context.device.type() != Device::Type::kNvidia ||
      (scale && std::abs(*scale) > std::numeric_limits<float>::max()))
    return Support::No("pinned varlen attention requires NVIDIA and an FP32-representable scale");
  return Support::Yes();
}
INFINIOPS_INTERNAL inline Support reshape_and_cache_flash_v1(
    const Context &context, const Tensor &key, const Tensor &value, const Tensor &slots,
    const Tensor &kc, const Tensor &vc) {
  if (context.device.type() != Device::Type::kNvidia || slots.stride(0) != 1 ||
      key.stride(2) != 1 || value.stride(2) != 1 || kc.stride(3) != 1 || vc.stride(3) != 1 ||
      key.size(1) > std::size_t(std::numeric_limits<int>::max()) || slots.size(0) > 65535)
    return Support::No("pinned KV write requires NVIDIA, contiguous head/slot dimensions and a bounded CUDA grid");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
