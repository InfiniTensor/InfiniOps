#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include "kernel.cuh"
#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/moe_align_block_size.h>

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MoeAlignBlockSize;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.moe_align_block_size.0";

Support maca_limits(const Contract::Args &args, const Contract::Attrs &attrs) {
  constexpr auto max_index = static_cast<std::size_t>(std::numeric_limits<int32_t>::max());
  std::size_t tokens = 0, sorted = 0, blocks = 0;
  if (attrs.num_experts <= 0 || attrs.num_experts >= 1024 || attrs.block_size <= 0 ||
      static_cast<std::uint64_t>(attrs.block_size) > max_index ||
      !rules::unary_detail::element_count(args.topk_ids, tokens) || tokens > max_index ||
      !rules::moe_align_detail::capacity(tokens, attrs.num_experts, attrs.block_size, sorted, blocks) ||
      sorted > max_index || (args.expert_map && args.expert_map->numel() > max_index))
    return Support::No("MetaX MoE alignment exceeds the int32 launch bounds");
  for (const auto *tensor : {&args.topk_ids, &args.sorted_token_ids, &args.experts_ids,
                            &args.num_tokens_post_pad, args.expert_map ? &*args.expert_map : nullptr}) {
    if (tensor && (!tensor->IsContiguous() || (tensor->numel() != 0 && !tensor->data())))
      return Support::No("MetaX MoE alignment needs contiguous operand storage");
  }
  return Support::Yes();
}

const char *launch_rejection(int ordinal, mcStream_t stream) {
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess || current != ordinal)
    return "MetaX MoE alignment requires the active tensor device";
  mcCtx_t active{};
  if (mcCtxGetCurrent(&active) != mcSuccess || !active)
    return "MetaX MoE alignment requires an active native context";
  if (stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(stream, &owner) != mcSuccess || owner != active)
      return "MetaX MoE alignment requires a stream in the active native context";
  }
  return nullptr;
}

class NativeAlignment final : public MoeAlignBlockSize {
public:
  using MoeAlignBlockSize::MoeAlignBlockSize;

  static bool supports(const Tensor &ids, const std::optional<Tensor> &map,
                       std::int64_t experts, std::int64_t block, const Tensor &sorted,
                       const Tensor &expert_ids, const Tensor &total) {
    const Contract::Args args{ids, map, sorted, expert_ids, total};
    const Contract::Attrs attrs{experts, block};
    return Contract::validate(Context(ids.device()), args, attrs, true) && maca_limits(args, attrs);
  }

protected:
  void Run(const Tensor ids, const std::optional<Tensor> map, std::int64_t,
           std::int64_t, Tensor sorted, Tensor expert_ids, Tensor total) const override {
    const auto stream = static_cast<mcStream_t>(stream_);
    if (const auto *reason = launch_rejection(ids.device().index(), stream))
      throw std::invalid_argument(reason);
    constexpr int threads = 256;
    const auto shared = static_cast<std::size_t>(num_experts_) * sizeof(std::int32_t);
    moe_align_block_size_detail::MoeAlignBlockSizeKernel<<<1, threads, shared, stream>>>(
        static_cast<const std::int32_t *>(ids.data()),
        map ? static_cast<const std::int32_t *>(map->data()) : nullptr,
        static_cast<std::int32_t *>(sorted.data()), static_cast<std::int32_t *>(expert_ids.data()),
        static_cast<std::int32_t *>(total.data()), numel_, static_cast<std::int32_t>(num_experts_),
        static_cast<std::int32_t>(block_size_), sorted_token_ids_size_, experts_ids_size_,
        map ? static_cast<std::int32_t>(map->numel()) : 0);
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }
};

struct Mapping : compat::MoeAlignBlockSizeCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    if (const auto *reason = launch_rejection(context.device.index(), static_cast<mcStream_t>(context.stream)))
      return Support::No(reason);
    return maca_limits(args, attrs);
  }
};

struct metax_moe_alignment final {
  static void publish(sdk::Registry &registry);
};

void metax_moe_alignment::publish(sdk::Registry &registry) {
  compat::add_overload<MoeAlignBlockSize, NativeAlignment, Mapping::Invocation>(
      registry, "MoeAlignBlockSize", provider_id, device, 0);
  compat::add_canonical_native_view<MoeAlignBlockSize, NativeAlignment, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_moe_alignment)
