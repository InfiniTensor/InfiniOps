#include <infini/ops/contracts/silu_and_mul.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kAscend;

class SiluAndMulPlan final : public sdk::Kernel<Contract> {
public:
  explicit SiluAndMulPlan(const Contract::Args &args) : submission_(args.input, args.out, true) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<aclrtStream>(context.stream), args.input, args.out, args.out.shape());
  }

private:
  ascend::aclnn::SiluAndMulSubmission submission_;
};

void register_silu_and_mul(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.silu_and_mul.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        const auto dtype = args.input.dtype();
        if (!context.stream || (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
                                dtype != DataType::kBFloat16) ||
            args.input.ndim() != 2 || !args.out.numel() ||
            !args.input.IsContiguous() || !args.out.IsContiguous())
          return Support::No("Ascend packed SiLU requires nonempty contiguous rank-two FP16, BF16, or FP32 "
                             "views on an explicit stream");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluAndMulPlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_silu_and_mul, register_silu_and_mul)
