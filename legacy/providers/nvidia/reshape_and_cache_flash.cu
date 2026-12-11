#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/reshape_and_cache_flash/submission.h"

namespace infini::ops {
namespace {
class NvidiaCacheWrite final : public ReshapeAndCacheFlash {
public:
  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;

  bool capture_safe() const override { return true; }

  void operator()(Tensor key, Tensor value, Tensor slot_mapping, Tensor, Tensor,
                  std::string, Tensor key_cache, Tensor value_cache) const override {
    const nvidia_kv_write::Geometry layout{
        dtype_, num_tokens_, num_heads_, head_size_, block_size_,
        key_token_stride_, value_token_stride_, key_head_stride_, value_head_stride_,
        key_cache_block_stride_, value_cache_block_stride_, key_cache_page_stride_,
        value_cache_page_stride_, key_cache_head_stride_, value_cache_head_stride_};
    nvidia_kv_write::submit(static_cast<cudaStream_t>(stream_), layout,
        key.data(), value.data(), static_cast<const std::int64_t *>(slot_mapping.data()),
        key_cache.data(), value_cache.data());
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_reshape_and_cache_flash_0(Registry &registry) {
  compat::add_overload<ReshapeAndCacheFlash, NvidiaCacheWrite, compat::ReshapeAndCacheFlashOverload0>(
      registry, "ReshapeAndCacheFlash", "lm.native.nvidia.reshape_and_cache_flash.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
