#include <infini/ops/contracts/take.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Take;
constexpr auto device = Device::Type::kNvidia;

class TakePlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    nvidia_take::Submission::run(static_cast<cudaStream_t>(context.stream),
                                 args.input, args.index, args.out);
  }
};

struct nvidia_cuda_take final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_take::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_TAKE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.take.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.take";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if ((args.input.numel() && !args.input.data()) ||
            (args.out.numel() && (!args.index.data() || !args.out.data())))
          return Support::No("pinned Take preparation requires nonempty storage");
        return nvidia_take::Submission::supports(args.input, args.index, args.out, false)
                   ? Support::Yes()
                   : Support::No("provider rejected metadata");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        nvidia_take::Submission::validate(args.input, args.index, args.out);
        return std::make_unique<TakePlan>();
      },
      device});
#ifdef INFINIOPS_NVIDIA_TAKE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_take)
