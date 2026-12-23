#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/reshape_and_cache_flash/submission.h"
#ifdef INFINIOPS_LM_PAGED_ATTENTION
#include "../../lm/adapters/attention/paged_write.h"
#endif

namespace infini::ops {
namespace {
class OriginalCacheWrite final : public ReshapeAndCacheFlash {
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
#ifdef INFINIOPS_LM_PAGED_ATTENTION
using NvidiaCacheWrite = compat::PagedWrite<OriginalCacheWrite, Device::Type::kNvidia>;
#else
using NvidiaCacheWrite = OriginalCacheWrite;
#endif
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_reshape_and_cache_flash_0, NvidiaCacheWrite)
