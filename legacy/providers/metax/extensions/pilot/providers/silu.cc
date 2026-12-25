#include "native/cuda/metax/ops/silu/kernel.h"
#include <infini/ops/compat/generated.h>

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.silu.0";
using Native = Operator<Silu, device>;

struct Mapping : compat::SiluCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &) {
    int current = -1;
    if (mcGetDevice(&current) != mcSuccess || current != context.device.index())
      return Support::No("MetaX SiLU requires its owning device");
    const auto count = args.out.numel();
    if (count == 0)
      return Support::Yes();
    if (args.out.data() && args.input.data() == args.out.data())
      return Support::No("MetaX SiLU requires disjoint output");
    constexpr auto index_limit =
        std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
    const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
    int max_grid = 0, max_threads = 0;
    if (mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
        mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
        max_threads < block ||
        max_grid <= 0 || count > index_limit ||
        (count - 1) / block + 1 > static_cast<std::size_t>(max_grid))
      return Support::No("MetaX SiLU exceeds the supported launch range");
    return Support::Yes();
  }
};

struct metax_pilot_silu final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_silu::publish(sdk::Registry &registry) {
  compat::add_overload<Silu, Native, compat::SiluOverload0>(
      registry, "Silu", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Silu, Native, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_silu)
