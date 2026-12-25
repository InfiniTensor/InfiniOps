#include <infini/ops/contracts/quick_gelu.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::QuickGelu;
constexpr auto device = Device::Type::kNvidia;

class QuickGeluPlan final : public sdk::Implementation<Contract> {
public:
  explicit QuickGeluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(context.stream), args.input, args.out);
  }

private:
  nvidia_quick_gelu::Submission submission_;
};

struct nvidia_cuda_quick_gelu final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_quick_gelu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_QUICK_GELU_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.quick_gelu.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.quick_gelu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return nvidia_quick_gelu::Submission::supports(args.input, args.out)
                   ? Support::Yes()
                   : Support::No("provider rejected metadata");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<QuickGeluPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_QUICK_GELU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_quick_gelu)
