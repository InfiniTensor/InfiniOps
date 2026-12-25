#include <infini/ops/contracts/layer_norm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::LayerNorm;
constexpr auto device = Device::Type::kNvidia;

class LayerNormPlan final : public sdk::Implementation<Contract> {
public:
  LayerNormPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, args.weight, args.bias, attrs.eps, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(context.stream),
                    args.input, args.weight, args.bias, args.out);
  }

private:
  nvidia_layer_norm::Submission submission_;
};

struct nvidia_cuda_layer_norm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_layer_norm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_LAYER_NORM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.layer_norm.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.layer_norm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        if (args.out.numel() && (!args.input.data() || !args.weight.data() ||
                                !args.out.data() || (args.bias && !args.bias->data())))
          return Support::No("pinned LayerNorm preparation requires nonempty storage");
        return nvidia_layer_norm::Submission::supports(args.input, args.weight, args.bias, args.out)
                   ? Support::Yes()
                   : Support::No("provider rejected metadata");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<LayerNormPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_LAYER_NORM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_layer_norm)
