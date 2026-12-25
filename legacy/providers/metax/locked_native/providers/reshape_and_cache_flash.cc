#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/reshape_and_cache_flash/submission.h"
#ifdef INFINIOPS_LM_PAGED_ATTENTION
#include "../../../../lm/adapters/attention/paged_write.h"
#endif

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.reshape_and_cache_flash.0";

class OriginalCacheWrite final : public ReshapeAndCacheFlash {
public:
  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;

  void operator()(Tensor key, Tensor value, Tensor slot_mapping, Tensor, Tensor,
                  std::string, Tensor key_cache, Tensor value_cache) const override {
    metax::submit_cache_write(stream_, layout_, key.data(), value.data(),
                             static_cast<const std::int64_t *>(slot_mapping.data()),
                             key_cache.data(), value_cache.data());
  }

private:
  const cuda_style::KvWriteGeometry layout_{
      dtype_, num_tokens_, num_heads_, head_size_, block_size_,
      key_token_stride_, value_token_stride_, key_head_stride_, value_head_stride_,
      key_cache_block_stride_, value_cache_block_stride_, key_cache_page_stride_,
      value_cache_page_stride_, key_cache_head_stride_, value_cache_head_stride_};
};

#ifdef INFINIOPS_LM_PAGED_ATTENTION
using MetaXCacheWrite = compat::PagedWrite<OriginalCacheWrite, Device::Type::kMetax>;
#else
using MetaXCacheWrite = OriginalCacheWrite;
#endif
void register_cache(sdk::Registry &registry) {
  compat::add_overload<ReshapeAndCacheFlash, MetaXCacheWrite, compat::ReshapeAndCacheFlashOverload0>(
      registry, "ReshapeAndCacheFlash", provider_id, device, 0, compat::legacy_fused_object);
}
} // namespace
struct metax_pilot_reshape_and_cache_flash final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cache(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_reshape_and_cache_flash)
