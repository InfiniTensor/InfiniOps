#include <infini/ops/contracts/softmax.h>

#include "submission.h"

#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kAscend;

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input,
                    attrs.dim < 0 ? attrs.dim + static_cast<int64_t>(args.input.ndim()) : attrs.dim,
                    args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<aclrtStream>(context.stream), args.input, args.out);
  }

private:
  ascend::aclnn::DescriptorExecution<ascend::aclnn::SoftmaxSubmission, false> submission_;
};

void register_softmax(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.softmax.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
         if (context.device.type() != device)
           return Support::No("wrong provider device");
         const bool bf16_last = args.input.dtype() == DataType::kBFloat16 &&
             args.input.ndim() <= 8 &&
             (attrs.dim == -1 || attrs.dim == static_cast<int64_t>(args.input.ndim()) - 1);
         if (!context.stream || (args.input.dtype() != DataType::kFloat32 && !bf16_last) ||
             args.input.dtype() != args.out.dtype() ||
             !args.out.numel() || !args.input.IsContiguous() || !args.out.IsContiguous() ||
             (args.out.data() && args.out.data() == args.input.data()))
           return Support::No("Ascend Softmax requires disjoint, nonempty contiguous FP32 or last-axis BF16 (rank <= 8) tensors on an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
         return std::make_unique<SoftmaxPlan>(args, attrs);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PACKAGE(register_softmax)
