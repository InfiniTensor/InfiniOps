#include <infini/ops/contracts/copy.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kAscend;

class CopyPlan final : public sdk::Kernel<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args)
      : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<aclrtStream>(context.stream), args.input, args.out);
  }

private:
  ascend::aclnn::CopyExecution<true> submission_;
};

void register_copy(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        const auto dtype = args.out.dtype();
        const bool int64_transpose = dtype == DataType::kInt64 &&
            args.input.ndim() == 2 && args.out.ndim() == 2 && args.out.IsContiguous() &&
            args.input.stride(0) == 1 && args.input.stride(1) == args.input.size(0);
        if (!context.stream ||
            (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
             dtype != DataType::kFloat32 && !int64_transpose))
          return Support::No("Ascend Copy requires an explicit stream and floating input or qualified int64 2D transpose");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CopyPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_copy, register_copy)

