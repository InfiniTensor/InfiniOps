#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../../../providers/common/cuda_style/silu/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.silu.0";
using Backend = Runtime<device>;

class MetaXSilu final : public Silu {
public:
  MetaXSilu(Tensor input, Tensor out) : Silu(input, out), submission_(input, out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SiluSubmission<Backend> submission_;
};

void register_silu(sdk::Registry &registry) {
  compat::add_overload<Silu, MetaXSilu, compat::SiluOverload0>(
      registry, "Silu", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_silu final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_silu(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_silu)
