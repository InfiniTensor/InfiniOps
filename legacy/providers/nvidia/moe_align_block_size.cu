#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/moe_align_block_size/submission.h"

namespace infini::ops {
namespace {
class NvidiaMoeAlignment final : public MoeAlignBlockSize {
public:
  using MoeAlignBlockSize::MoeAlignBlockSize;

  bool capture_safe() const override { return true; }

protected:
  void Run(Tensor topk_ids, std::optional<Tensor> expert_map, std::int64_t, std::int64_t,
           Tensor sorted_token_ids, Tensor experts_ids, Tensor num_tokens_post_pad) const override {
    const nvidia_moe_alignment::Geometry layout{
        topk_ids_metadata_.device().index(), numel_, sorted_token_ids_size_, experts_ids_size_,
        static_cast<std::int32_t>(num_experts_), static_cast<std::int32_t>(block_size_)};
    nvidia_moe_alignment::submit(static_cast<cudaStream_t>(stream_), layout,
        static_cast<const std::int32_t *>(topk_ids.data()),
        expert_map ? static_cast<const std::int32_t *>(expert_map->data()) : nullptr,
        expert_map ? static_cast<std::int32_t>(expert_map->numel()) : 0,
        static_cast<std::int32_t *>(sorted_token_ids.data()),
        static_cast<std::int32_t *>(experts_ids.data()),
        static_cast<std::int32_t *>(num_tokens_post_pad.data()));
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_moe_align_block_size_0(Registry &registry) {
  compat::add_overload<MoeAlignBlockSize, NvidiaMoeAlignment, compat::MoeAlignBlockSizeOverload0>(
      registry, "MoeAlignBlockSize", "lm.native.nvidia.moe_align_block_size.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
