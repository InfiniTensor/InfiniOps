#include <infini/ops/contracts/add_v2.h>

#include "../common/native_backend.h"
#include "execution.h"

namespace {
using namespace infini::ops;
using Contract = contracts::AddV2;
constexpr auto device = Device::Type::kAscend;

class AddPlan final : public sdk::Implementation<Contract> {
public:
  AddPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : execution_(args.input, args.other, args.out, attrs.alpha, &context) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    execution_.run(static_cast<aclrtStream>(context.stream), args.input, args.other, args.out);
  }

private:
  ascend::aclnn::AddExecution<true> execution_;
};

void register_add(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto dtype = args.out.dtype();
        const auto *out = args.out.data();
        const bool floating = dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
                              dtype == DataType::kFloat32;
        const bool integer = (dtype == DataType::kInt32 || dtype == DataType::kInt64) &&
                             attrs.alpha == 1 &&
                             args.input.IsContiguous() && args.other.IsContiguous() &&
                             args.out.IsContiguous();
        if (!context.stream || !args.out.numel() ||
            (out && (out == args.input.data() || out == args.other.data())) ||
            (!floating && !integer))
          return Support::No("Ascend Add requires an explicit stream, nonempty disjoint floating tensors or contiguous INT32/INT64 with alpha=1");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AddPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_add_v2, register_add)
