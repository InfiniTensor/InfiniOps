#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <infini/ops/contracts/foreach_div_scalar.h>

#include "arithmetic.h"

namespace {
using namespace infini::ops;
using ascend::cann91::Binding;
constexpr auto device = Device::Type::kAscend;

template <class Contract, int inputs>
void add(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const auto &args, const auto &) {
      for (const auto &tensor : args.self)
        if (tensor.numel() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return Support::No("Ascend foreach quotient supports at most INT32_MAX elements per entry");
      return Binding::current(ctx).owner ? Support::Yes()
          : Support::No("Ascend foreach quotient requires an active 910B2C context and stream");
    },
    [](const Context &ctx, const auto &, const auto &) { return std::make_unique<ascend::cann91::ForeachPlan<Contract, inputs>>(ctx); },
    device});
  registry.set_default<Contract>(device, id);
}

struct ascend_ascendc_foreach_quotient final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_foreach_quotient::publish(sdk::Registry &registry) {
  add<contracts::ForeachDivScalar, 1>(registry, "ascend.ascendc.foreach_div_scalar.f32");
  add<contracts::ForeachAddcdivScalar, 3>(registry, "ascend.ascendc.foreach_addcdiv_scalar.f32");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_foreach_quotient)
