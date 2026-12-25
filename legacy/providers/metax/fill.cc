#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../providers/common/cuda_style/fill/submission.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class LegacyFill final : public Fill {
public:
  LegacyFill(Tensor input, double value, Tensor out) : Fill(input, value, out), submission_(out) {}

  void operator()(Tensor, double value, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), out, value);
  }

  void operator()(Tensor, Tensor, Tensor) const override {
    assert(false && "The CUDA `Fill` provider does not support Tensor values.");
  }

private:
  cuda_style::FillSubmission<Backend> submission_;
};

void register_fill(sdk::Registry &registry) {
  compat::add_overload<Fill, LegacyFill, compat::FillOverload0>(
      registry, "Fill", "pilot.metax.fill.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_fill final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fill(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_fill)
