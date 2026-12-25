#include "row.h"
#include <infini/ops/contracts/rms_norm.h>

namespace {
using namespace infini::ops;
using Op = contracts::RmsNorm;

const nine::Image *lookup(const Op::Args &a) {
  return nine::lookup(a.input, a.weight, a.out, nine::nine_row);
}

class NinePlan final : public nine::RowPlan<Op> {
public:
  NinePlan(Device device, const nine::Image &image) : RowPlan(device, image, "nine_row") {}
  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) override {
    launch(ctx, a.input, a.weight, a.out, attrs.eps);
  }
};

sdk::Provider<Op> describe() {
  return {"external.nvidia.rms_norm.ninetoothed_aot", Op::hash,
      [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        if (ctx.device.type() != Device::Type::kNvidia || !nine::compatible(ctx.device, lookup(a)))
          return Support::No("no NineToothed image for this matrix");
        return Support::Yes();
      },
      [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<NinePlan>(ctx.device, *lookup(a));
      }, Device::Type::kNvidia};
}
} // namespace
struct external_nine_rms final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(describe());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_nine_rms)
