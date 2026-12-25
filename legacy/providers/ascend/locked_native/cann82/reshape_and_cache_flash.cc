#include "base/reshape_and_cache_flash.h"
#include "../../../../../providers/ascend/ascendc/reshape_and_cache_flash/execution.h"
#include <infini/ops/compat/generated.h>

#include <stdexcept>
#include <tuple>

namespace {
using namespace infini::ops;
namespace cache = ascend::cache;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.cann82.reshape_and_cache_flash.0";

auto geometry_fields(const cache::Geometry &g) {
  return std::tie(g.tokens, g.heads, g.width, g.page, g.blocks, g.element_size,
                  g.key_token, g.key_head, g.value_token, g.value_head,
                  g.key_cache_block, g.key_cache_page, g.key_cache_head,
                  g.value_cache_block, g.value_cache_page, g.value_cache_head);
}

class CacheWriter final : public ReshapeAndCacheFlash {
public:
  static bool supports(const Tensor &key, const Tensor &value, const Tensor &slots,
                       const Tensor &k_scale, const Tensor &v_scale,
                       const std::string &mode, const Tensor &kc, const Tensor &vc) {
    return ReshapeAndCacheFlash::supports(key, value, slots, k_scale, v_scale, mode, kc, vc) &&
           cache::supports_geometry(key, value, slots, kc, vc);
  }

  CacheWriter(Tensor key, Tensor value, Tensor slots, Tensor k_scale, Tensor v_scale,
              std::string mode, Tensor kc, Tensor vc)
      : ReshapeAndCacheFlash(key, value, slots, k_scale, v_scale, mode, kc, vc),
        prepared_(cache::prepare(key, value, slots, kc, vc)) {}

  void operator()(Tensor key, Tensor value, Tensor slots, Tensor k_scale, Tensor v_scale,
                  std::string mode, Tensor kc, Tensor vc) const override {
    if (!supports(key, value, slots, k_scale, v_scale, mode, kc, vc))
      throw std::invalid_argument("AscendC paged KV replay requires supported metadata");
    const auto live = cache::prepare(key, value, slots, kc, vc);
    if (key.dtype() != dtype_ || geometry_fields(live) != geometry_fields(prepared_))
      throw std::invalid_argument("AscendC paged KV replay metadata differs from the prepared geometry");
    cache::submit(prepared_, stream_, key.data(), value.data(), slots.data(), kc.data(), vc.data());
  }

private:
  cache::Geometry prepared_;
};

void register_cache_writer(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_CANN82_LEGACY_PAGED_ONLY
  using Legacy = compat::ReshapeAndCacheFlashOverload0;
  compat::add_overload<ReshapeAndCacheFlash, CacheWriter, Legacy, true>(
      registry, "ReshapeAndCacheFlash", provider_id, device, 0,
      [](const Context &, const Legacy::Args &args, const Legacy::Attrs &attrs) {
        const auto &key_cache = std::get<6>(args);
        const auto &value_cache = std::get<7>(args);
        // The legacy extension admits the canonical page format. The typed
        // provider also serves valid strided cache views.
        if (key_cache.ndim() != 4 || value_cache.ndim() != 4 ||
            key_cache.size(1) != 256 || !key_cache.IsContiguous() ||
            !value_cache.IsContiguous())
          return Support::No("legacy paging requires contiguous 256-token pages");
        return std::apply(
            [&](const auto &...values) {
              return compat::supports_config<CacheWriter>(0, attrs.get(), values...);
            },
            args);
      });
#else
  compat::add_overload<ReshapeAndCacheFlash, CacheWriter,
                       compat::ReshapeAndCacheFlashOverload0>(
      registry, "ReshapeAndCacheFlash", provider_id, device, 0,
      compat::legacy_interface_only);
#endif
}
} // namespace

struct pilot_ascend_cann82_reshape_and_cache_flash final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cache_writer(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_cann82_reshape_and_cache_flash)
