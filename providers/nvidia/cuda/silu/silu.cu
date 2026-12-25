#include <infini/ops/contracts/silu.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/silu/domain.h"
#include "../../../common/cuda_style/silu/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Silu;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class SiluPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SiluSubmission<Backend> submission_;
};

struct nvidia_cuda_silu final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_silu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_UNARY_SILU_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.silu.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.silu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (context.device.type() != device ||
            Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA SiLU requires its owning device");
        return cuda_style::silu_domain(args.input, args.out);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_UNARY_SILU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_silu)
