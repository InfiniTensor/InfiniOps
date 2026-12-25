#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/reshape_and_cache_flash/execution.h"

namespace infini::ops {
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kCambricon>
    : public ReshapeAndCacheFlash {
public:
  Operator(Tensor key, Tensor value, Tensor slots, Tensor k_scale, Tensor v_scale,
           std::string mode, Tensor key_cache, Tensor value_cache)
      : ReshapeAndCacheFlash(key, value, slots, k_scale, v_scale, mode, key_cache, value_cache),
        config_(cambricon::cache::prepare<false>(key.device())) {}

  void operator()(Tensor key, Tensor value, Tensor slots, Tensor, Tensor,
                  std::string, Tensor key_cache, Tensor value_cache) const override {
    using namespace cambricon::cache;
    const Geometry geometry{dtype_, num_tokens_, num_heads_, head_size_, block_size_,
                            key_token_stride_, value_token_stride_, key_head_stride_,
                            value_head_stride_, key_cache_block_stride_, value_cache_block_stride_,
                            key_cache_page_stride_, value_cache_page_stride_,
                            key_cache_head_stride_, value_cache_head_stride_};
    submit<false>(geometry, config_, stream_, key.data(), value.data(), slots.data(),
                  key_cache.data(), value_cache.data());
  }

private:
  cambricon::cache::LaunchConfig config_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
void register_cache(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<ReshapeAndCacheFlash, device>;
  compat::add_overload<ReshapeAndCacheFlash, Native, compat::ReshapeAndCacheFlashOverload0>(
      registry, "ReshapeAndCacheFlash", "pilot.cambricon.reshape_and_cache_flash.0",
      device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_reshape_and_cache_flash final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cache(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_reshape_and_cache_flash)
