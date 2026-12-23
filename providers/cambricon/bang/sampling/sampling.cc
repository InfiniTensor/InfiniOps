#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::TopKTopPSamplingFromLogits;
constexpr auto device = Device::Type::kCambricon;

class SamplingPlan final : public sdk::Implementation<Contract> {
public:
  explicit SamplingPlan(const Contract::Args &args) : submission_(args.logits, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<cnrtQueue_t>(context.stream), args.logits, args.top_k,
                    args.top_p, args.indices, !attrs.top_k_first, args.seed, args.offset,
                    args.out);
  }

private:
  cambricon::SamplingSubmission<true> submission_;
};

void register_sampling(sdk::Registry &registry) {
  const auto id = std::string("pilot.cambricon.top_k_top_p_sampling_from_logits.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
        if (!attrs.deterministic || args.logits.dtype() == DataType::kFloat64 ||
            !args.logits.IsContiguous() || !args.out.IsContiguous() ||
            !args.top_k.IsContiguous() || !args.top_p.IsContiguous() ||
            (args.indices && !args.indices->IsContiguous()) ||
            args.logits.size(0) > limit || args.logits.size(1) > limit || args.out.size(0) > limit ||
            (args.out.size(0) && !args.logits.size(0)))
          return Support::No("Cambricon sampling requires deterministic mode, contiguous controls and bounded A16/F32 logits");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SamplingPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_bang_sampling, register_sampling)
