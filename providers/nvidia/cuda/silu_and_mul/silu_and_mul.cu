#include <infini/ops/contracts/silu_and_mul.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/silu_and_mul/submission.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class SiluAndMulPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluAndMulPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

  bool capture_safe() const override { return true; }

private:
  cuda_style::SiluAndMulSubmission<Backend> submission_;
};

sdk::Provider<Contract> nvidia_silu_and_mul() {
  return {"nvidia.cuda.silu_and_mul", Contract::hash,
          [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
            if (context.device.type() != device)
              return Support::No("NVIDIA packed SiLU requires an NVIDIA context");
            // The frozen kernel computes the global thread index in 32 bits.
            constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
            if (args.out.numel() > max_elements)
              return Support::No("NVIDIA packed SiLU exceeds the launch index range");
            int current = -1;
            if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0
                || context.device.index() != current)
              return Support::No("NVIDIA packed SiLU requires its owning device");
            return Support::Yes();
          },
          [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
            return std::make_unique<SiluAndMulPlan>(args);
          }, device};
}

struct nvidia_cuda_silu_and_mul final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_silu_and_mul::publish(sdk::Registry &registry) {
  auto provider = nvidia_silu_and_mul();
#ifdef INFINIOPS_NVIDIA_SILU_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.silu_and_mul.0:") + Contract::hash;
  provider.id = id;
#endif
  registry.add<Contract>(std::move(provider));
#ifdef INFINIOPS_NVIDIA_SILU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_silu_and_mul)
