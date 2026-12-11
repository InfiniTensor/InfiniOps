#pragma once
#include <infini/ops/runtime.h>
#include <infini/ops/rules/moe_align_block_size_v1.h>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support moe_align_block_size_v1(
    const Context &context, const Tensor &topk_ids, const std::optional<Tensor> &expert_map,
    const Tensor &sorted_token_ids, const Tensor &experts_ids, const Tensor &num_tokens_post_pad,
    int64_t num_experts, int64_t block_size) {
  std::size_t tokens = 0, sorted = 0, blocks = 0;
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int32_t>::max());
  if (context.device.type() != Device::Type::kNvidia || num_experts <= 0 || num_experts >= 1024 ||
      block_size <= 0 || static_cast<std::uint64_t>(block_size) > limit ||
      !rules::unary_detail::element_count(topk_ids, tokens) || tokens > limit ||
      !rules::moe_align_detail::capacity(tokens, num_experts, block_size, sorted, blocks) ||
      sorted > limit || (expert_map && expert_map->numel() > limit))
    return Support::No("pinned MoE alignment requires NVIDIA, <1024 experts and int32 launch bounds");
  for (const auto *tensor : {&topk_ids, &sorted_token_ids, &experts_ids, &num_tokens_post_pad,
                             expert_map ? &*expert_map : nullptr}) {
    if (!tensor) continue;
    if (!tensor->IsContiguous() || (tensor->numel() && !tensor->data()))
      return Support::No("pinned MoE alignment requires contiguous operand storage");
  }
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
