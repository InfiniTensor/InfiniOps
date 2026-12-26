#include "../stream_context.h"
#include "../../../common/cuda_style/gated_delta_rule/plan.h"

namespace infini::ops::metax_delta {
namespace gd = cuda_style::gated_delta;
gd::Launch submit, submit_folded;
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
struct Folded : Backend {
  static constexpr auto launch = &submit_folded;
  static bool current(const Context &ctx) { return metax::owns_stream(ctx); }
};

template<class Contract>
void add_folded(sdk::Registry &registry, const char *id) {
  registry.add_variant<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const typename Contract::Args &a, const typename Contract::Attrs &v) {
        if (auto ok = gd::supports<Contract, Folded>(ctx, a, v); !ok) return ok;
        if (!Folded::current(ctx)) return Support::No("expected an owned MetaX stream");
        // Bounded geometry keeps all device offsets in int32 and the fixed
        // replay window within the shared square-root workspace budget.
        if (a.q.size(0) != 1 || a.q.size(1) < 32 || a.q.size(1) > 672 ||
            a.q.size(2) > 64 || a.q.size(3) != 128 || a.v.size(3) != 128)
          return Support::No("folded delta needs B=1, T=32..672, H<=64 and Dk=Dv=128");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &a, const typename Contract::Attrs &) {
        return std::make_unique<gd::Plan<Contract, Folded>>(a);
      }, Backend::device});
}

struct metax_maca_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void metax_maca_gated_delta_rule::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "metax.maca.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "metax.maca.gated_delta_rule_backward");
  add_folded<gd::Forward>(r, "metax.maca.gated_delta_rule.folded");
  add_folded<gd::Backward>(r, "metax.maca.gated_delta_rule_backward.folded");
  r.set_default<gd::Forward>(Backend::device, "metax.maca.gated_delta_rule");
  r.set_default<gd::Backward>(Backend::device, "metax.maca.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::metax_delta

using metax_maca_gated_delta_rule = infini::ops::metax_delta::metax_maca_gated_delta_rule;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gated_delta_rule)
