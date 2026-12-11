#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kCambricon;

bool has_uniform_rows(const Tensor &tensor) {
  if (tensor.stride(-1) != 1)
    return false;
  for (std::size_t i = 0; i + 2 < tensor.ndim(); ++i) {
    const auto stride = static_cast<std::size_t>(tensor.stride(i + 1));
    if ((stride && tensor.size(i + 1) > std::numeric_limits<std::size_t>::max() / stride) ||
        static_cast<std::size_t>(tensor.stride(i)) != tensor.size(i + 1) * stride)
      return false;
  }
  return true;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  if (args.input.ndim() < 2 || !has_uniform_rows(args.input) ||
      !has_uniform_rows(args.residual) || (args.weight && args.weight->stride(0) != 1))
    return Support::No("Cambricon fused residual RMS requires rank at least two, uniform rows and contiguous weights");
  return Support::Yes();
}

class FusedAddRmsNormKernel final : public sdk::Kernel<Contract> {
public:
  explicit FusedAddRmsNormKernel(const Contract::Args &args)
      : layout_{args.input.numel() / args.input.size(-1), args.input.size(-1),
                args.input.stride(-2), args.residual.stride(-2)},
        submission_(args.input.device()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(context.stream, layout_, args.input, args.residual, args.weight,
                    attrs.epsilon);
  }

private:
  cambricon::FusedAddRmsNormLayout layout_;
  cambricon::FusedAddRmsNormSubmission submission_;
};

void register_fused_add_rms_norm(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.fused_add_rms_norm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<FusedAddRmsNormKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_bang_fused_add_rms_norm, register_fused_add_rms_norm)
