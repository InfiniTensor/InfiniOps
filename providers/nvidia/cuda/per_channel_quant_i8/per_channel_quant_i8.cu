#include <infini/ops/contracts/per_channel_quant_i8.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::PerChannelQuantI8;
constexpr auto device = Device::Type::kNvidia;

class PerChannelPlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    nvidia_per_channel_i8_detail::submit(static_cast<cudaStream_t>(context.stream),
                                         args.x, args.packed, args.scale);
  }
};

struct nvidia_cuda_per_channel_quant_i8 final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_per_channel_quant_i8::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_PER_CHANNEL_I8_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.per_channel_quant_i8.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.per_channel_quant_i8";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return nvidia_per_channel_i8_detail::supports(args.x, args.packed, args.scale)
                   ? Support::Yes() : Support::No("unsupported per-channel INT8 operands");
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<PerChannelPlan>();
      },
      device});
#ifdef INFINIOPS_NVIDIA_PER_CHANNEL_I8_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_per_channel_quant_i8)
