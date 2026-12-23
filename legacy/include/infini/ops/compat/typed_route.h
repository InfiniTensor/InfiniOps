#pragma once
#include <infini/ops/compat/contract.h>

namespace infini::ops::compat {

// The public legacy signature has one product slot. Explicit slot 0 pins the
// assembled default. Only product-default calls may use the typed selector.
template <class Key> class TypedRoute {
  using Mapping = ExecutionFamily<Key>;
  using C = typename Mapping::Contract;
  using Values = typename Mapping::Args;
  using Attrs = typename C::Attrs;

  static Policy policy(const Config &config, Device::Type device) {
    const bool automatic = config.implementation_index() == Config::kAutomaticImplementation;
    if ((!automatic && config.implementation_index() != 0) || !device_enabled(device))
      throw sdk::LegacySelectionError("unavailable implementation slot");
    if (automatic || config.is_product_default() || config.needs_implementation_resolution())
      return {};
    auto id = LegacyRegistry::typed_default<C>(device);
    if (id.empty())
      throw sdk::LegacySelectionError("no product default");
    return {std::move(id)};
  }

  // The Plan owns preparation resources. The legacy object borrows the
  // caller's current stream and explicit workspace on each invocation.
  struct State final : StoredExecution<Mapping> {
    sdk::Plan<C> plan;
    Attrs attrs;
    std::unique_ptr<Config> config;
    State(sdk::Plan<C> &&p, Attrs a, const Config &cfg)
        : StoredExecution<Mapping>(p.prepared_device()), plan(std::move(p)),
          attrs(std::move(a)), config(cfg.Clone()) {
      if (!config) throw std::invalid_argument("Config::Clone returned null");
    }
    bool has_binding() const override { return true; }
    void reset_owner() noexcept override {}
    std::size_t workspace_size_in_bytes() const override {
      return plan.workspace_size_in_bytes();
    }
    bool capture_safe() const override { return plan.capture_safe(); }
    void run_binding(const Context &ctx, const Values &values,
                     const InvocationState &) override {
      if (!(Mapping::attrs(values, *config) == attrs))
        throw std::invalid_argument("prepared attributes have changed");
      plan.run(ctx, Mapping::project(values));
    }
  };

public:
  static std::size_t cache_epoch() {
    return CacheEpoch<Key>::value.load(std::memory_order_relaxed);
  }
  static std::vector<std::size_t> indices(Device::Type device) {
    if (!device_enabled(device) || LegacyRegistry::typed_default<C>(device).empty())
      return {};
    return {0};
  }
  static bool can(const Config &config, const Values &values) {
    try {
      const auto device = arguments_device(values);
      const auto selected = policy(config, device.type());
      return static_cast<bool>(sdk::global_registry().can_prepare<C>(
          Context(device), Mapping::project(values),
          Mapping::attrs(values, config), selected));
    } catch (const sdk::LegacySelectionError &) {
      return false;
    }
  }
  static std::unique_ptr<Operator<Key>> make(const Config &config,
                                             const Values &values) {
    const auto device = arguments_device(values);
    auto attrs = Mapping::attrs(values, config);
    auto plan = sdk::global_registry().prepare<C>(
        Context(device), Mapping::project(values), attrs, policy(config, device.type()));
    return std::make_unique<Operator<Key>>(
        std::make_unique<State>(std::move(plan), std::move(attrs), config));
  }
  static void call(const Handle &handle, const Config &config, const Values &values) {
    auto ctx = context(handle, arguments_device(values));
    const auto &registry = sdk::global_registry();
    auto args = Mapping::project(values);
    auto attrs = Mapping::attrs(values, config);
    auto key = std::make_tuple(ctx.stream,
                               config.implementation_index(), config.is_product_default(),
                               config.needs_implementation_resolution(), Mapping::key(attrs));
    auto prepare = [&] {
      return registry.prepare_for<C>(ctx, args, attrs, sdk::Use::Cached,
                                     policy(config, ctx.device.type()));
    };
    using Hasher = sdk::PlanCacheHasher<typename C::Metadata, decltype(key)>;
    sdk::cached_call<C, decltype(key), decltype(prepare), Hasher,
                     sdk::StrictPlanSubmit, TypedRoute>(
        registry, ctx, args, key, std::move(prepare));
  }
  static void invoke(const Operator<Key> &op, const Values &values) {
    op.prepared_execution().run_binding(
        op.execution_context(arguments_device(values)), values, {});
  }
};

inline int64_t checked_signed_size(std::size_t n) {
  if (n > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
    throw sdk::LegacySelectionError("size outside signed attribute range");
  return static_cast<int64_t>(n);
}
} // namespace infini::ops::compat
