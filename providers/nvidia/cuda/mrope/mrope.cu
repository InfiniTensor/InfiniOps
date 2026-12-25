#include <infini/ops/contracts/mrope.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/mrope/domain.h"
#include "../../../common/cuda_style/mrope/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Mrope;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class MropePlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    cuda_style::launch_mrope<Backend>(
        static_cast<Backend::Stream>(context.stream), args.q, args.k, args.cos, args.sin, args.p,
        attrs.head_size, attrs.rotary_dim, attrs.sections_t, attrs.sections_h, attrs.sections_w,
        attrs.interleaved, args.qo, args.ko);
  }
};

struct nvidia_cuda_mrope final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_mrope::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_MROPE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.mrope.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.mrope";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        auto support = cuda_style::mrope_domain(
            context, args.q, args.k, args.cos, args.sin, args.p, args.qo, args.ko, attrs.rotary_dim);
        if (!support)
          return support;
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA MRoPE requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<MropePlan>();
      },
      device});
#ifdef INFINIOPS_NVIDIA_MROPE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_mrope)
