#include <infini/ops/contracts/add.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../plan_metadata.h"
#include "../../../common/cuda_style/add/submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class AddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()), attrs.alpha);
  }

private:
#ifdef INFINIOPS_NVIDIA_ADD_FROZEN_PROFILE
  cuda_style::AddSubmission<Backend, nvidia::PlanMetadata> submission_;
#else
  cuda_style::AddSubmission<Backend, nvidia::PlanMetadata, true> submission_;
#endif
};

struct nvidia_cuda_add final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_add::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_ADD_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.add.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.add";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA Add requires an NVIDIA context");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned NVIDIA Add exceeds the kernel index range");
        if (args.out.numel() && args.out.data() &&
            (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
          return Support::No("pinned NVIDIA Add requires disjoint output storage");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA Add requires its owning device");
        if (!nvidia::PlanMetadata::accepts(static_cast<Backend::Stream>(context.stream)))
          return Support::No("NVIDIA stream does not belong to the current context");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AddPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_ADD_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_add)
