#include "native/cuda/metax/ops/reshape_and_cache_flash/kernel.h"
#include <infini/ops/compat/generated.h>

#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.reshape_and_cache_flash.0";
using Native = Operator<ReshapeAndCacheFlash, device>;

struct MetaXCacheMapping : compat::ReshapeAndCacheFlashCanonicalMapping {
  static Support supports(const Context &, const Contract::Args &args,
                          const Contract::Attrs &) {
    if (args.slot_mapping.size(0) > 65535 ||
        args.key.size(1) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      return Support::No("MetaX cache writes exceed the launch grid dimensions");
    // The native supports() checks the contiguous slot and head coordinates.
    // Values of the slots remain live GPU inputs on every execution.
    return Support::Yes();
  }
};

struct metax_pilot_reshape_and_cache_flash final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_reshape_and_cache_flash::publish(sdk::Registry &registry) {
  compat::add_overload<ReshapeAndCacheFlash, Native, compat::ReshapeAndCacheFlashOverload0>(
      registry, "ReshapeAndCacheFlash", provider_id, device, 0, compat::legacy_fused_object);
  compat::add_canonical_native_view<ReshapeAndCacheFlash, Native, MetaXCacheMapping, true>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_reshape_and_cache_flash)
