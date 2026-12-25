#include "native/cambricon/ops/gelu/kernel.h"
#include "native/cambricon/ops/relu/kernel.h"
#include "native/cambricon/ops/sigmoid/cnnl.h"
#include "native/cambricon/ops/silu/cnnl.h"
#include <infini/ops/compat/generated.h>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

template <class Operation, class Invocation>
void add_activation(sdk::Registry &registry, const char *legacy_name, const char *provider_id) {
  using Native = Operator<Operation, device>;
  compat::add_overload<Operation, Native, Invocation>(
      registry, legacy_name, provider_id, device, 0, compat::legacy_interface_only);
}

void register_activations(sdk::Registry &registry) {
  add_activation<Gelu, compat::GeluOverload0>(registry, "Gelu", "pilot.cambricon.gelu.0");
  add_activation<Relu, compat::ReluOverload0>(registry, "Relu", "pilot.cambricon.relu.0");
  add_activation<Sigmoid, compat::SigmoidOverload0>(registry, "Sigmoid", "pilot.cambricon.sigmoid.0");
  add_activation<Silu, compat::SiluOverload0>(registry, "Silu", "pilot.cambricon.silu.0");
}
} // namespace

struct pilot_cambricon_activations final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_activations(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_activations)
