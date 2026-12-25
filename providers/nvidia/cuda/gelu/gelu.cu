#include <infini/ops/contracts/gelu.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/gelu/submission.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Gelu;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class GeluPlan final : public sdk::Implementation<Contract> {
public:
  explicit GeluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out,
                    {attrs.tanh_approximation});
  }

private:
#ifdef INFINIOPS_NVIDIA_GELU_FROZEN_PROFILE
  cuda_style::GeluSubmission<Backend> submission_;
#else
  cuda_style::GeluSubmission<Backend, true> submission_;
#endif
};

struct nvidia_cuda_gelu final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_gelu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_GELU_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.gelu.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.gelu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (context.device.type() != device ||
            Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA GELU requires its owning device");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned unary activation exceeds the CUDA kernel index range");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<GeluPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_GELU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_gelu)
