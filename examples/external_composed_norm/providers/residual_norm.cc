#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/rms_norm.h>

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
using Add = contracts::Add;
using Norm = contracts::RmsNorm;

constexpr Add::Attrs add_attrs{1.0};

Add::Args add_args(const Contract::Args &args) {
  return {args.input, args.residual, args.residual};
}

Norm::Args norm_args(const Contract::Args &args, float *unit_weight) {
  if (args.weight)
    return {args.residual, *args.weight, args.input};
  return {args.residual,
          Tensor(unit_weight, {args.input.size(-1)}, DataType::kFloat32,
                 args.input.device()),
          args.input};
}

class ComposedNorm final : public sdk::Kernel<Contract> {
public:
  ComposedNorm(const sdk::Registry &registry, const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs)
      : unit_weight_(args.weight ? 0 : args.input.size(-1), 1.0f),
        add_(registry.prepare<Add>(
            context, add_args(args), add_attrs)),
        norm_(registry.prepare<Norm>(
            context, norm_args(args, unit_weight_.data()), {attrs.epsilon})) {
    if (add_.workspace_size_in_bytes() || norm_.workspace_size_in_bytes())
      throw std::invalid_argument(
          "composed norm expects workspace-free CPU child plans");
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto add = add_args(args);
    const auto norm = norm_args(args, unit_weight_.data());
    // Reject binding issues for either child before mutating residual.
    add_.validate_execution(context, add);
    norm_.validate_execution(context, norm);
    add_.run(context, add);
    norm_.run(context, norm);
  }

private:
  std::vector<float> unit_weight_;
  sdk::Plan<Add> add_;
  sdk::Plan<Norm> norm_;
};

void register_norm(sdk::Registry &registry, bool use_host) {
  registry.add_composed<Contract>(
      "external.cpu.fused_add_rms_norm.composed", Device::Type::kCpu,
      [](const Context &context, const Contract::Args &args,
         const Contract::Attrs &) {
        if (context.device.type() != Device::Type::kCpu ||
            args.input.dtype() != DataType::kFloat32)
          return Support::No("composed norm requires CPU float32");
        return Support::Yes();
      },
      [use_host](const sdk::Registry &local, const Context &context,
                 const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto &children = use_host ? sdk::global_registry() : local;
        auto add = children.can_prepare<Add>(context, add_args(args), add_attrs);
        if (!add)
          return add;
        return children.can_prepare<Norm>(context, norm_args(args, nullptr),
                                          {attrs.epsilon});
      },
      [use_host](const sdk::Registry &local, const Context &context,
                 const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto &children = use_host ? sdk::global_registry() : local;
        return std::make_unique<ComposedNorm>(children, context, args, attrs);
      });
}

void register_local_norm(sdk::Registry &registry) { register_norm(registry, false); }
} // namespace

namespace infini::ops::examples {
// This consumer deliberately uses the installed process-lifetime registry.
INFINIOPS_INTERNAL void register_composed_norm_using_host(sdk::Registry &registry) {
  register_norm(registry, true);
}
} // namespace infini::ops::examples

struct external_cpu_composed_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_local_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_cpu_composed_norm)
