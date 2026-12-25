#include <infini/ops/contracts/cast.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Cast;
constexpr auto device = Device::Type::kNvidia;

class CastPlan final : public sdk::Implementation<Contract> {
public:
  explicit CastPlan(const Tensor &out) : elements_(out.numel()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    nvidia::cast_detail::submit(static_cast<cudaStream_t>(context.stream),
                                args.input, args.out, elements_);
  }

private:
  std::size_t elements_;
};

struct nvidia_cuda_cast final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_cast::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_CAST_FROZEN_PROFILE
  constexpr bool extended = false;
  const auto id = std::string("lm.native.nvidia.cast.0:") + Contract::hash;
#else
  constexpr bool extended = true;
  const std::string id = "nvidia.cuda.cast";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device || !nvidia::cast_detail::supports(args.input, args.out, extended))
          return Support::No("NVIDIA Cast requires a supported contiguous dtype pair on its owning device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CastPlan>(args.out);
      },
      device});
#ifdef INFINIOPS_NVIDIA_CAST_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_cast)
