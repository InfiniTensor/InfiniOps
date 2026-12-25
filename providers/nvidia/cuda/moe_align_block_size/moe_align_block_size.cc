#include <infini/ops/contracts/moe_align_block_size.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MoeAlignBlockSize;
constexpr auto device = Device::Type::kNvidia;

Support qualify(const Contract::Args &args, const Contract::Attrs &attrs) {
  std::size_t tokens = 0, sorted = 0, blocks = 0;
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (attrs.num_experts <= 0 || attrs.num_experts >= 1024 || attrs.block_size <= 0 ||
      static_cast<std::uint64_t>(attrs.block_size) > limit ||
      !rules::unary_detail::element_count(args.topk_ids, tokens) || tokens > limit ||
      !rules::moe_align_detail::capacity(tokens, attrs.num_experts, attrs.block_size, sorted, blocks) ||
      sorted > limit || (args.expert_map && args.expert_map->numel() > limit))
    return Support::No("pinned MoE alignment requires NVIDIA, <1024 experts and int32 launch bounds");
  for (const auto *tensor : {&args.topk_ids, &args.sorted_token_ids, &args.experts_ids,
                             &args.num_tokens_post_pad, args.expert_map ? &*args.expert_map : nullptr}) {
    if (tensor && (!tensor->IsContiguous() || (tensor->numel() && !tensor->data())))
      return Support::No("pinned MoE alignment requires contiguous operand storage");
  }
  return Support::Yes();
}

class AlignmentPlan final : public sdk::Implementation<Contract> {
public:
  AlignmentPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_{args.topk_ids.device().index(), args.topk_ids.numel(), args.sorted_token_ids.numel(),
                  args.experts_ids.numel(), static_cast<std::int32_t>(attrs.num_experts),
                  static_cast<std::int32_t>(attrs.block_size)} {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    nvidia_moe_alignment::submit(static_cast<cudaStream_t>(context.stream), geometry_,
        static_cast<const std::int32_t *>(args.topk_ids.data()),
        args.expert_map ? static_cast<const std::int32_t *>(args.expert_map->data()) : nullptr,
        args.expert_map ? static_cast<std::int32_t>(args.expert_map->numel()) : 0,
        static_cast<std::int32_t *>(const_cast<void *>(args.sorted_token_ids.data())),
        static_cast<std::int32_t *>(const_cast<void *>(args.experts_ids.data())),
        static_cast<std::int32_t *>(const_cast<void *>(args.num_tokens_post_pad.data())));
  }

private:
  nvidia_moe_alignment::Geometry geometry_;
};

struct nvidia_cuda_moe_align_block_size final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_moe_align_block_size::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_MOE_ALIGNMENT_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.moe_align_block_size.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.moe_align_block_size";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return qualify(args, attrs);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AlignmentPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_MOE_ALIGNMENT_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_moe_align_block_size)
