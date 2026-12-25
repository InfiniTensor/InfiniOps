#include <infini/ops/contracts/deepseek_moe.h>

#include "engine.h"

namespace {
using namespace infini::ops;
using Contract = contracts::DeepseekMoe;
constexpr auto device = Device::Type::kNvidia;

nvidia_deepseek_moe::Geometry geometry(const Contract::Args &a) {
  return nvidia_deepseek_moe::describe(a.hidden, a.ids, a.gate.front().size(0), a.gate.size());
}

nvidia_deepseek_moe::Operands operands(const Contract::Args &a) {
  return {a.output, a.hidden, a.ids, a.weights, a.gate, a.up, a.down};
}

class DeepseekPlan final : public sdk::Implementation<Contract> {
public:
  DeepseekPlan(const Context &ctx, const Contract::Args &a)
      : execution_(nvidia_deepseek_moe::Execution::prepare_modern(ctx.device.index(), geometry(a))) {}

  std::size_t workspace_size_in_bytes() const override {
    return execution_.workspace_size_in_bytes<false>();
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    execution_.run_modern(ctx.device.index(), static_cast<cudaStream_t>(ctx.stream), ctx.workspace,
                         ctx.workspace_size_in_bytes, [&] {
      return nvidia_deepseek_moe::Bindings{const_cast<void *>(a.output.data()), a.hidden.data(),
          a.ids.data(), a.weights.data(), a.gate, a.up, a.down};
    });
  }

private:
  const nvidia_deepseek_moe::Execution execution_;
};

struct nvidia_cublas_deepseek_moe final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cublas_deepseek_moe::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_DEEPSEEK_MOE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.deepseek_moe.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cublas.deepseek_moe";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        return nvidia_deepseek_moe::qualify(ctx, geometry(a), operands(a));
      },
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<DeepseekPlan>(ctx, a);
      },
      device});
#ifdef INFINIOPS_NVIDIA_DEEPSEEK_MOE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cublas_deepseek_moe)
