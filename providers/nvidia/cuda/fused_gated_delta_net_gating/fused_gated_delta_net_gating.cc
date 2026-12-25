#include <infini/ops/contracts/fused_gated_delta_net_gating.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedGatedDeltaNetGating;
constexpr auto device = Device::Type::kNvidia;

class DeltaGatingPlan final : public sdk::Implementation<Contract> {
public:
  DeltaGatingPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : layout_(nvidia_delta_gating::make_layout({args.a_log, args.a, args.b, args.dt_bias,
                                                args.g, args.beta_output}, attrs.beta, attrs.threshold)) {
    nvidia_delta_gating::check_device(context.device.index());
  }

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    nvidia_delta_gating::check_device(context.device.index());
    nvidia_delta_gating::submit(static_cast<cudaStream_t>(context.stream), args.a.dtype(), layout_,
        args.a_log.data(), args.a.data(), args.b.data(), args.dt_bias.data(),
        static_cast<float *>(const_cast<void *>(args.g.data())),
        static_cast<float *>(const_cast<void *>(args.beta_output.data())));
  }

private:
  nvidia_delta_gating::Layout layout_;
};

struct nvidia_cuda_fused_gated_delta_net_gating final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_fused_gated_delta_net_gating::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_DELTA_GATING_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.fused_gated_delta_net_gating.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.fused_gated_delta_net_gating";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        std::size_t total = 0;
        return rules::unary_detail::element_count(args.a, total) && nvidia_delta_gating::supports_grid(total)
            ? Support::Yes() : Support::No("pinned delta gating requires a bounded CUDA grid");
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<DeltaGatingPlan>(context, args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_DELTA_GATING_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_fused_gated_delta_net_gating)
