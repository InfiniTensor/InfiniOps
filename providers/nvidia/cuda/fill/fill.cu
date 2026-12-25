#include <infini/ops/contracts/fill.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../plan_metadata.h"
#include "../../../common/cuda_style/fill/domain.h"
#include "../../../common/cuda_style/fill/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class FillPlan final : public sdk::Implementation<Contract> {
public:
  explicit FillPlan(const Tensor &out) : submission_(out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.out, attrs.value);
  }

private:
#ifdef INFINIOPS_NVIDIA_FILL_FROZEN_PROFILE
  cuda_style::FillSubmission<Backend, true, nvidia::PlanMetadata> submission_;
#else
  cuda_style::FillSubmission<Backend, true, nvidia::PlanMetadata, true> submission_;
#endif
};

struct nvidia_cuda_fill final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_fill::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_FILL_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.fill.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.fill";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA Fill requires an NVIDIA context");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA Fill requires its owning device");
        if (!nvidia::PlanMetadata::accepts(static_cast<Backend::Stream>(context.stream)))
          return Support::No("NVIDIA stream does not belong to the current context");
        return cuda_style::fill_domain(args.out);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<FillPlan>(args.out);
      },
      device});
#ifdef INFINIOPS_NVIDIA_FILL_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_fill)
