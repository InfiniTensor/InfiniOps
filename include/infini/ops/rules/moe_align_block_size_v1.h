#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
namespace moe_align_detail {
inline bool capacity(std::size_t tokens, std::size_t experts, std::size_t block,
                     std::size_t &sorted, std::size_t &blocks) {
  const auto limit = std::numeric_limits<std::size_t>::max();
  if (!experts || !block) return false;
  if (tokens < experts) {
    if (tokens && block > limit / tokens) return false;
    sorted = tokens * block;
  } else {
    if (block - 1 > (limit - tokens) / experts) return false;
    sorted = tokens + experts * (block - 1);
  }
  blocks = sorted / block + (sorted % block != 0);
  return true;
}
} // namespace moe_align_detail

template <unsigned Version, class Args, class Attrs>
Support moe_align_block_size(const Context &, const Args &args, const Attrs &attrs,
                             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported MoE alignment rule version");
  std::size_t tokens = 0, sorted = 0, blocks = 0;
  if (args.topk_ids.ndim() != 2 || attrs.num_experts <= 0 || attrs.block_size <= 0 ||
      !unary_detail::element_count(args.topk_ids, tokens) ||
      !moe_align_detail::capacity(tokens, static_cast<std::size_t>(attrs.num_experts),
          static_cast<std::size_t>(attrs.block_size), sorted, blocks))
    return Support::No("MoE alignment requires rank-two IDs and bounded positive expert/block counts");
  if (args.sorted_token_ids.ndim() != 1 || args.sorted_token_ids.size(0) < sorted ||
      args.experts_ids.ndim() != 1 || args.experts_ids.size(0) < blocks ||
      args.num_tokens_post_pad.shape() != Tensor::Shape{1} ||
      (args.expert_map && (args.expert_map->ndim() != 1 || !args.expert_map->size(0))))
    return Support::No("MoE alignment output capacity or expert map shape is invalid");
  for (const auto *tensor : {&args.topk_ids, &args.sorted_token_ids, &args.experts_ids,
                             &args.num_tokens_post_pad, args.expert_map ? &*args.expert_map : nullptr}) {
    if (tensor && tensor->dtype() != DataType::kInt32)
      return Support::No("MoE alignment uses signed int32 data");
  }
  const Tensor *outputs[] = {&args.sorted_token_ids, &args.experts_ids, &args.num_tokens_post_pad};
  for (std::size_t i = 0; i < 3; ++i) {
    auto output_support = unary_detail::validate_storage(*outputs[i], *outputs[i], require_storage,
                                                         unary_detail::Aliasing::ExactInput);
    if (!output_support) return output_support;
    for (const auto *input : {&args.topk_ids, args.expert_map ? &*args.expert_map : nullptr}) {
      if (!input || !input->numel()) continue;
      auto support = unary_detail::validate_storage(*input, *outputs[i], require_storage,
                                                   unary_detail::Aliasing::Disjoint);
      if (!support) return support;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!outputs[j]->numel()) continue;
      auto support = unary_detail::validate_storage(*outputs[j], *outputs[i], require_storage,
                                                   unary_detail::Aliasing::Disjoint);
      if (!support) return support;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
