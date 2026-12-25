#include "native/cuda/metax/ops/gelu/kernel.h"
#include "native/cuda/metax/ops/relu/kernel.h"
#include "native/cuda/metax/ops/sigmoid/kernel.h"
#include <infini/ops/compat/generated.h>

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;

template <class Canonical>
struct Mapping : Canonical {
  using Contract = typename Canonical::Contract;

  static Support supports(const Context &, const typename Contract::Args &args,
                          const typename Contract::Attrs &) {
    constexpr auto limit =
        std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
    if (args.out.numel() > limit)
      return Support::No("MetaX activation exceeds the kernel index range");
    return Support::Yes();
  }
};

template <class Operation, class Canonical>
void add_activation(sdk::Registry &registry, const char *name,
                    const char *provider_id) {
  using Native = Operator<Operation, device>;
  compat::add_overload<Operation, Native, typename Canonical::Invocation>(
      registry, name, provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Operation, Native, Mapping<Canonical>>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}

struct metax_pilot_activations final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_activations::publish(sdk::Registry &registry) {
  add_activation<Gelu, compat::GeluCanonicalMapping>(
      registry, "Gelu", "pilot.metax.gelu.0");
  add_activation<Relu, compat::ReluCanonicalMapping>(
      registry, "Relu", "pilot.metax.relu.0");
  add_activation<Sigmoid, compat::SigmoidCanonicalMapping>(
      registry, "Sigmoid", "pilot.metax.sigmoid.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_activations)
