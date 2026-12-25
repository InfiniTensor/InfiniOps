#include <infini/ops/contracts/routed_swiglu_moe.h>

#include "engine.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RoutedSwigluMoe;
constexpr auto device = Device::Type::kNvidia;

nvidia_routed_swiglu_moe::Geometry geometry(const Contract::Args &a) {
  return nvidia_routed_swiglu_moe::describe(a.hidden, a.ids, a.gate.front().size(0), a.gate.size());
}

nvidia_routed_swiglu_moe::Operands operands(const Contract::Args &a) {
  return {a.output, a.hidden, a.ids, a.weights, a.gate, a.up, a.down};
}

class RoutedSwiGLUPlan final : public sdk::Implementation<Contract> {
public:
  RoutedSwiGLUPlan(const Context &ctx, const Contract::Args &a)
      : execution_(nvidia_routed_swiglu_moe::Execution::prepare(ctx.device.index(), geometry(a))) {}

  std::size_t workspace_size_in_bytes() const override {
    return execution_.workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    execution_.run(ctx.device.index(), static_cast<cudaStream_t>(ctx.stream), ctx.workspace,
                         ctx.workspace_size_in_bytes, [&] {
      return nvidia_routed_swiglu_moe::Bindings{const_cast<void *>(a.output.data()), a.hidden.data(),
          a.ids.data(), a.weights.data(), a.gate, a.up, a.down};
    });
  }

private:
  const nvidia_routed_swiglu_moe::Execution execution_;
};

struct nvidia_cublas_routed_swiglu_moe final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cublas_routed_swiglu_moe::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cublas.routed_swiglu_moe";
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        return nvidia_routed_swiglu_moe::qualify(ctx, geometry(a), operands(a));
      },
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<RoutedSwiGLUPlan>(ctx, a);
      },
      device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cublas_routed_swiglu_moe)
