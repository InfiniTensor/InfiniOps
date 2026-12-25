#include <mcr/mc_runtime.h>
#include "../../../common/cuda_style/gated_delta_rule/plan.h"

namespace infini::ops::metax_delta {
namespace gd = cuda_style::gated_delta;
gd::Launch submit;
namespace {
struct Backend {
  static constexpr auto device = Device::Type::kMetax;
  static constexpr auto launch = &submit;
  static bool current(const Context &ctx) {
    int index = -1;
    return ctx.device.type() == device &&
           mcGetDevice(&index) == mcSuccess && index == ctx.device.index() && ctx.stream;
  }
  static Support supports_device(const Context &ctx) {
    if (!current(ctx))
      return Support::No("gated delta needs the active MetaX device and explicit stream");
    int width = 0;
    if (mcDeviceGetAttribute(&width, mcDeviceAttributeWarpSize, ctx.device.index()) != mcSuccess ||
        width != 64)
      return Support::No("gated delta requires a verified wave with 32-lane subgroups");
    return Support::Yes();
  }
};
struct metax_maca_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void metax_maca_gated_delta_rule::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "metax.maca.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "metax.maca.gated_delta_rule_backward");
  r.set_default<gd::Forward>(Backend::device, "metax.maca.gated_delta_rule");
  r.set_default<gd::Backward>(Backend::device, "metax.maca.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::metax_delta

using metax_maca_gated_delta_rule = infini::ops::metax_delta::metax_maca_gated_delta_rule;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gated_delta_rule)
