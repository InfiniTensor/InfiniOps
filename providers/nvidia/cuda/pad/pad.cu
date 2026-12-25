#include <infini/ops/contracts/pad_constant.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::PadConstant;
constexpr auto device = Device::Type::kNvidia;

class PadPlan final : public sdk::Implementation<Contract> {
public:
  PadPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, attrs.padding, attrs.value, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(context.stream), args.input, args.out);
  }

private:
  nvidia_pad_detail::Submission submission_;
};

struct nvidia_cuda_pad final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_pad::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_PAD_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.pad.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.pad";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return nvidia_pad_detail::Submission::supports(args.input, attrs.padding, args.out)
                   ? Support::Yes()
                   : Support::No("unsupported NVIDIA Pad metadata, device or alias");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<PadPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_PAD_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_pad)
