#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kAscend;

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args)
      : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<aclrtStream>(context.stream), args.input, args.out, &context);
  }

private:
  ascend::aclnn::CopyExecution<true> submission_;
};

struct ascend_aclnn_copy final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_copy::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (auto ok = movement::transfer::supports(context); !ok) return ok;
        const auto dtype = args.out.dtype();
        // The existing ACLNN descriptor handles nonnegative input strides,
        // including zero-stride expansion. Only write dense integer outputs.
        const bool integer = (dtype == DataType::kInt64 || dtype == DataType::kInt32) &&
                             args.input.ndim() <= 8 && args.out.ndim() <= 8 &&
                             args.out.IsContiguous();
        if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
            dtype != DataType::kFloat32 && !integer)
          return Support::No("Ascend Copy requires an explicit stream and floating input or dense I32/I64 output of rank at most eight");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        if (auto direct = movement::DirectCopy::prepare(context, args)) return direct;
        return std::make_unique<CopyPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_copy)

