#include <infini/ops/contracts/moe_fused_gate.h>

#include "../common/moe_device_guard.h"
#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MoeFusedGate;
constexpr auto device = Device::Type::kNvidia;

Support qualify(const Contract::Args &args, const Contract::Attrs &attrs) {
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  const auto tokens = args.input.size(0), experts = args.input.size(1), topk = args.weights.size(1);
  if (!nvidia_moe_gate::supports_groups(static_cast<std::size_t>(attrs.groups), experts) ||
      tokens > limit || experts > limit || topk > limit || (topk && tokens > limit / topk))
    return Support::No("pinned MoE gate requires bounded power-of-two groups and int32 launch geometry");
  for (const auto *tensor : {&args.weights, &args.indices, &args.input, &args.bias}) {
    if (!tensor->IsContiguous() || (tensor->numel() && !tensor->data()))
      return Support::No("pinned MoE gate requires contiguous operand storage");
  }
  return Support::Yes();
}

class GatePlan final : public sdk::Implementation<Contract> {
public:
  GatePlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : layout_{args.input.size(0), args.input.size(1), args.weights.size(1),
                static_cast<std::size_t>(attrs.groups), static_cast<std::size_t>(attrs.selected_groups),
                static_cast<std::size_t>(attrs.shared), attrs.scale, attrs.apply_scale, args.input.dtype()} {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    MoeDeviceGuard guard(context.device.index());
    nvidia_moe_gate::submit(static_cast<cudaStream_t>(context.stream), layout_,
        args.input.data(), static_cast<const float *>(args.bias.data()),
        static_cast<float *>(const_cast<void *>(args.weights.data())),
        static_cast<std::int32_t *>(const_cast<void *>(args.indices.data())));
  }

private:
  nvidia_moe_gate::Geometry layout_;
};

struct nvidia_cuda_moe_fused_gate final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_moe_fused_gate::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_MOE_FUSED_GATE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.moe_fused_gate.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.moe_fused_gate";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return qualify(args, attrs);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GatePlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_MOE_FUSED_GATE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_moe_fused_gate)
