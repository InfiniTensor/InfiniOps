#include <infini/ops/contracts/rms_norm.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/rms_norm/submission.h"

#ifdef INFINIOPS_RMS_ENABLE_VARIANTS
#include "block_variants.h"
#endif

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class RmsNormPlan final : public sdk::Implementation<Contract> {
public:
  explicit RmsNormPlan(const Contract::Args &args, int block = 0)
      : submission_(args.input, args.out, block) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.weight, attrs.eps, args.out);
  }

private:
  cuda_style::RmsNormSubmission<Backend> submission_;
};

struct nvidia_cuda_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_rms_norm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_RMS_NORM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.rms_norm.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.rms_norm";
#endif
  sdk::Provider<Contract> base{
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA RMSNorm requires an NVIDIA context");
        if (args.input.dtype() == DataType::kFloat64 ||
            args.weight.dtype() == DataType::kFloat64)
          return Support::No("pinned NVIDIA RMSNorm does not implement float64");
        constexpr auto max_rows = static_cast<Tensor::Size>(
            std::numeric_limits<std::int32_t>::max());
        const auto batch = args.out.size(0);
        const auto heads = args.out.ndim() == 3 ? args.out.size(1) : 1;
        if (heads && batch > max_rows / heads)
          return Support::No("pinned NVIDIA RMSNorm row count exceeds launcher limits");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA RMSNorm requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<RmsNormPlan>(args);
      },
      device};
  registry.add<Contract>(base);
#ifdef INFINIOPS_RMS_BLOCK_VARIANTS
  for (int block : {INFINIOPS_RMS_BLOCK_VARIANTS}) {
    auto variant = base;
    variant.id = "nvidia.cuda.rms_norm.b" + std::to_string(block);
    variant.prepare = [block](const Context &, const Contract::Args &args,
                              const Contract::Attrs &) {
      return std::make_unique<RmsNormPlan>(args, block);
    };
    registry.add<Contract>(std::move(variant));
  }
#endif
#ifdef INFINIOPS_NVIDIA_RMS_NORM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rms_norm)
