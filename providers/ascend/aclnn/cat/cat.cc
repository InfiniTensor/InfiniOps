#include <infini/ops/contracts/cat.h>
#include "../../../common/copy/transfer.h"

#include "../common/native_backend.h"
#include "execution.h"

#include <algorithm>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
constexpr auto device = Device::Type::kAscend;

class CatPlan final : public sdk::Implementation<Contract> {
public:
  CatPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : execution_(args.inputs,
                   attrs.dim < 0 ? attrs.dim + static_cast<int64_t>(args.out.ndim()) : attrs.dim,
                   args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    execution_.run_with_workspace(static_cast<aclrtStream>(context.stream), scratch_slot_.on(context), args.inputs, args.out);
  }

private:
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::CatExecution<true> execution_;
};

class RoutedPlan final : public sdk::Implementation<Contract> {
public:
  explicit RoutedPlan(sdk::Plan<Contract> plan) : plan_(std::move(plan)) {}
  bool capture_safe() const override { return plan_.capture_safe(); }
  std::size_t workspace_size_in_bytes() const override { return plan_.workspace_size_in_bytes(); }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override { plan_.run(ctx, args); }
private:
  sdk::Plan<Contract> plan_;
};
struct ascend_aclnn_cat final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_cat::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.cat.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         if (auto ok = movement::transfer::supports(context); !ok) return ok;
         const auto dtype = args.out.dtype();
         const bool supported_dtype = dtype == DataType::kFloat32 || dtype == DataType::kFloat16 ||
                               dtype == DataType::kBFloat16 || dtype == DataType::kInt32 || dtype == DataType::kInt64;
         if (!context.stream || !supported_dtype || args.inputs.size() < 2 || !args.out.numel() || !args.out.IsContiguous() ||
             !std::all_of(args.inputs.begin(), args.inputs.end(), [](const auto &tensor) {
               return tensor.IsContiguous() && tensor.numel();
             }))
           return Support::No("Ascend ACLNN Cat requires at least two nonempty contiguous FP32, FP16, BF16, INT32, or INT64 inputs and an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
         return std::make_unique<CatPlan>(args, attrs);
       }, device});
  const auto runtime = std::string("runtime.contiguous.cat:") + Contract::hash;
  const auto routed = std::string("ascend.composed.cat:") + Contract::hash;
  registry.add_composed<Contract>(routed, device,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return Support::Yes(); },
    [id, runtime](const sdk::Registry &reg, const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      auto vendor = reg.can_prepare<Contract>(ctx, args, attrs, Policy{id});
      return vendor ? vendor : reg.can_prepare<Contract>(ctx, args, attrs, Policy{runtime});
    },
    [id, runtime](const sdk::Registry &reg, const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      const auto chosen = reg.can_prepare<Contract>(ctx, args, attrs, Policy{id}) ? id : runtime;
      return std::make_unique<RoutedPlan>(reg.prepare<Contract>(ctx, args, attrs, Policy{chosen}));
    });
  registry.set_default<Contract>(device, routed);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_cat)
