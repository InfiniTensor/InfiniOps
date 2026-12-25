#include <infini/ops/contracts/sum.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kNvidia;

#ifdef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
constexpr bool extended_layout = false;
#else
constexpr bool extended_layout = true;
#endif

class SumPlan final : public sdk::Implementation<Contract> {
public:
  SumPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, attrs.dim, attrs.keepdim, std::nullopt, args.out, extended_layout) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    nvidia_sum::Submission::validate(args.input, attrs.dim, attrs.keepdim, std::nullopt, args.out, extended_layout);
    submission_.run(static_cast<cudaStream_t>(context.stream), args.input, args.out);
  }

private:
  nvidia_sum::Submission submission_;
};

struct nvidia_cuda_sum final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_sum::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.sum.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.sum";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (!args.input.data() || !args.out.data())
          return Support::No("pinned Sum preparation requires storage");
        return nvidia_sum::Submission::supports(args.input, attrs.dim, attrs.keepdim,
                                                 std::nullopt, args.out, false, extended_layout)
                   ? Support::Yes()
                   : Support::No("provider rejected metadata");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SumPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_sum)
