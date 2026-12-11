#include <infini/ops/contracts/cat.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
constexpr auto device = Device::Type::kNvidia;

class CatPlan final : public sdk::Kernel<Contract> {
public:
  CatPlan(const sdk::Registry &registry, const Context &context,
          const Contract::Args &args, const Contract::Attrs &attrs, const Policy &copy)
      : submission_(registry, context, args.inputs, args.out, attrs.dim, copy) {}

  bool capture_safe() const override { return submission_.capture_safe(); }
  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (!submission_.launch_if_fast(static_cast<cudaStream_t>(context.stream), args.inputs, args.out))
      submission_.run_children<true>(context, args.inputs, args.out, [](std::size_t) {});
  }

private:
  nvidia_cat::Submission submission_;
};

void register_cat(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_CAT_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.cat.0:") + Contract::hash;
  const auto copy = nvidia_cat::frozen_copy_policy();
#else
  const std::string id = "nvidia.cuda.cat";
  const Policy copy{};
#endif
  registry.add_composed<Contract>(
      id, device,
      [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current != context.device.index())
          return Support::No("NVIDIA Cat requires its owning device");
        return Support::Yes();
      },
      [copy](const sdk::Registry &local, const Context &context,
             const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto dim = nvidia_cat::axis(attrs.dim, args.out);
        if (nvidia_cat::fast_path(args.inputs, args.out, dim))
          return Support::Yes();
        const auto slices = nvidia_cat::output_slices(args.inputs, args.out, dim);
        for (std::size_t i = 0; i < args.inputs.size(); ++i) {
          auto support = local.can_prepare<contracts::Copy>(
              context, {args.inputs[i], slices[i]}, {false}, copy);
          if (!support)
            return support;
        }
        return Support::Yes();
      },
      [copy](const sdk::Registry &local, const Context &context,
             const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<CatPlan>(local, context, args, attrs, copy);
      });
#ifdef INFINIOPS_NVIDIA_CAT_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_cat, register_cat)
