#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::TopKTopPSamplingFromLogits;
constexpr auto device = Device::Type::kCpu;

class SamplingPlan final : public sdk::Implementation<Contract> {
public:
  explicit SamplingPlan(const Contract::Args &args)
      : layout_{args.out.size(0), args.logits.size(1)} {}

  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &) override {
    cpu::submit_frozen_sampling(layout_, args.logits, args.top_k, args.top_p,
                                args.seed, args.offset, args.out);
  }
private:
  cpu::SamplingLayout layout_;
};

struct cpu_native_top_k_top_p_sampling_from_logits final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_top_k_top_p_sampling_from_logits::publish(sdk::Registry &registry) {
  // Retain the already published typed ID as well as the frozen RNG algorithm.
  const auto id = std::string("pilot.cambricon_host.top_k_top_p_sampling_from_logits.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        if (!attrs.top_k_first || !attrs.deterministic || args.indices)
          return Support::No("CPU sampling requires deterministic top-k-first without row selection");
        if (args.logits.size(1) > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return Support::No("CPU sampling vocabulary exceeds the output index range");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SamplingPlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_top_k_top_p_sampling_from_logits)
