#include "native/cuda/metax/ops/convolution/kernel.h"
#include <infini/ops/compat/generated.h>

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.convolution.0";
using Native = Operator<Convolution, device>;

struct Mapping : compat::ConvolutionCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &) {
    int current = -1, max_grid = 0, max_threads = 0;
    const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
    if (mcGetDevice(&current) != mcSuccess || current != context.device.index() ||
        mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
        mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
        max_grid <= 0 || max_threads < block)
      return Support::No("MetaX convolution requires its owning device and launch geometry");
    const auto count = args.out.numel();
    constexpr auto index_limit =
        std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
    // The fixed kernel forms its linear index in unsigned device arithmetic.
    if (count > index_limit ||
        (count && (count - 1) / block + 1 > static_cast<std::size_t>(max_grid)))
      return Support::No("MetaX convolution exceeds the kernel grid/index range");
    return Support::Yes();
  }
};

struct metax_pilot_convolution final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_convolution::publish(sdk::Registry &registry) {
  compat::add_overload<Convolution, Native, compat::ConvolutionOverload0>(
      registry, "Convolution", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Convolution, Native, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_convolution)
