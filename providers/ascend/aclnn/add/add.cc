#include <infini/ops/contracts/add.h>

#include "../common/native_backend.h"
#include "execution.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kAscend;

// Ignore broadcast axes only. The remaining read-only storage must be packed.
bool packed_or_expanded(const Tensor &input) {
  std::size_t span = 1;
  for (auto axis = input.ndim(); axis > 0; --axis) {
    const auto i = axis - 1;
    if (input.size(i) == 1 || input.stride(i) == 0)
      continue;
    if (input.stride(i) != static_cast<Tensor::Stride>(span))
      return false;
    span *= input.size(i);
  }
  return true;
}

class AddPlan final : public sdk::Implementation<Contract> {
public:
  AddPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : execution_(args.input, args.other, args.out, attrs.alpha, &context) {}

  Support binding_support(const Context &context) const override {
    if (const auto *error = execution_.binding_error(static_cast<aclrtStream>(context.stream)))
      return Support::No(error);
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    execution_.run_with_workspace(static_cast<aclrtStream>(context.stream), scratch_slot_.on(context), args.input, args.other, args.out);
  }

private:
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::AddExecution<true> execution_;
};

struct ascend_aclnn_add final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_add::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto dtype = args.out.dtype();
        const auto *out = args.out.data();
        const bool floating = dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
                              dtype == DataType::kFloat32;
        const bool integer = (dtype == DataType::kInt32 || dtype == DataType::kInt64) &&
            attrs.alpha == 1 && args.out.IsContiguous() &&
            ((args.input.IsContiguous() && args.other.IsContiguous()) ||
             (dtype == DataType::kInt64 && args.out.ndim() <= 8 &&
              args.out.numel() <= std::numeric_limits<int>::max() &&
              packed_or_expanded(args.input) && packed_or_expanded(args.other)));
        if (!context.stream || !args.out.numel() ||
            (out && (out == args.input.data() || out == args.other.data())) ||
            (!floating && !integer))
          return Support::No("Ascend Add requires an explicit stream, nonempty disjoint floating tensors or contiguous INT32/INT64 with alpha=1 (packed INT64 inputs may expand)");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AddPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_add)
