#include <infini/ops/contracts/mul_integer.h>

#include "../../../common/stream_binding.h"
#include "../execution.h"

#include <limits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::MulInteger;
using Binding = ascend::cann91::Binding;

// CANN 9.1 aclnnMul preserves the low N bits for matching INT32/INT64
// operands. Share the native submission, not Mul's no-overflow contract.
class WrappedMul final : public sdk::Implementation<Contract> {
public:
  WrappedMul(const Context &context, const Contract::Args &args)
      : binding_(Binding::require(context)), submission_(args.input, args.other, args.out) {}

  Support binding_support(const Context &context) const override {
    const auto active = Binding::current(context);
    if (active.owner != binding_.owner || active.stream != binding_.stream ||
        active.stream_id != binding_.stream_id)
      return Support::No("Ascend MulInteger requires the original context and stream");
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run_with_workspace(static_cast<aclrtStream>(context.stream), scratch_slot_.on(context), args.input, args.other, args.out);
  }

private:
  Binding binding_;
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::DescriptorExecution<ascend::aclnn::MulSubmission, false> submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (!Binding::current(context).owner)
    return Support::No("Ascend MulInteger requires an explicit stream on the current 910B2C device");
  for (const auto *tensor : {&args.input, &args.other, &args.out}) {
    if (!tensor->IsContiguous() || tensor->ndim() > 8 || !tensor->numel() ||
        tensor->numel() > std::numeric_limits<int>::max())
      return Support::No("Ascend MulInteger requires nonempty contiguous tensors of rank <= 8 with INT32 indexing");
  }
  return Support::Yes();
}

struct ascend_aclnn_mul_integer final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_mul_integer::publish(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kAscend;
  const auto id = std::string("ascend.aclnn.mul_integer:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<WrappedMul>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_mul_integer)
