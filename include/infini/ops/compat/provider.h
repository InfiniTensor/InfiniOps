#pragma once
#include <infini/ops/compat/contract.h>
#include <infini/ops/compat/native_execute.h>

namespace infini::ops::compat {
// Only a manifest-pinned imported implementation may request the exact old
// ProviderSupports fallback. New providers must supply a real query.
struct LegacyInterfaceOnly {};
inline constexpr LegacyInterfaceOnly legacy_interface_only{};
template <class Concrete, class Tuple> struct ConfigConstructor;
template <class Concrete, class... Args>
struct ConfigConstructor<Concrete, std::tuple<Args...>> {
  static constexpr bool with_config =
      std::is_constructible_v<Concrete, const Config &, Args...>;
  static constexpr bool plain = std::is_constructible_v<Concrete, Args...>;
};
template <class Concrete, class... Args>
auto supports_config(int, const Config &config, const Args &...args)
    -> decltype(Concrete::supports(config, args...), Support{}) {
  return Concrete::supports(config, args...)
             ? Support::Yes()
             : Support::No("provider rejected typed configuration or metadata");
}
template <class Concrete, class... Args>
auto supports_plain(int, const Args &...args)
    -> decltype(Concrete::supports(args...), Support{}) {
  return Concrete::supports(args...)
             ? Support::Yes()
             : Support::No("provider rejected metadata");
}
template <class Concrete, class... Args>
Support supports_plain(long, const Args &...) {
  // A constructor is not a side-effect-free capability query. Imported
  // implementations lacking supports need an explicit qualification callback.
  return Support::No("imported provider has no metadata qualification");
}
template <class Concrete, class... Args>
auto imported_supports_plain(int, const Args &...args)
    -> decltype(Concrete::supports(args...), Support{}) {
  return supports_plain<Concrete>(0, args...);
}
template <class Concrete, class... Args>
Support imported_supports_plain(long, const Args &...) {
  return Support::Yes();
}
template <class Concrete, class... Args>
auto imported_supports_config(int, const Config &config, const Args &...args)
    -> decltype(Concrete::supports(config, args...), Support{}) {
  return supports_config<Concrete>(0, config, args...);
}
template <class Concrete, class... Args>
Support imported_supports_config(long, const Config &config,
                                 const Args &...args) {
  if (config.requires_config_aware_provider())
    return Support::No("provider does not consume typed configuration");
  return imported_supports_plain<Concrete>(0, args...);
}
template <class Concrete, class... Args>
Support supports_config(long, const Config &config, const Args &...args) {
  if (config.requires_config_aware_provider())
    return Support::No("provider does not consume typed configuration");
  return supports_plain<Concrete>(0, args...);
}

template <class Derived, class Family, bool Qualified>
struct ImportedExecutionBinding {};

template <class Derived, class Family>
struct ImportedExecutionBinding<Derived, Family, true>
    : sdk::PreparedExecutionBinding<Family> {
  void execute_binding(const Context &context,
                       const typename Family::Args &args) override {
    static_cast<Derived *>(this)->execute_legacy(
        context, args, typename Family::InvocationState{});
  }
  void execute_binding_with_state(
      const Context &context, const typename Family::Args &args,
      const typename Family::InvocationState &state) override {
    static_cast<Derived *>(this)->execute_legacy(context, args, state);
  }
  void reset_owner() noexcept override {
    static_cast<Derived *>(this)->reset_legacy_owner();
  }
  void
  update_configuration(typename Family::ConfigurationUpdate update) override {
    static_cast<Derived *>(this)->update_legacy_configuration(
        std::move(update));
  }
};

template <class Key, class Concrete, class Contract, bool Qualified = false>
class ImportedKernel final
    : public sdk::Kernel<Contract>,
      public ImportedExecutionBinding<
          ImportedKernel<Key, Concrete, Contract, Qualified>,
          typename Contract::ExecutionFamily, Qualified> {
public:
  using Family = typename Contract::ExecutionFamily;
  ImportedKernel(const Context &context, const typename Contract::Args &args,
                 const typename Contract::Attrs &attrs, std::size_t slot) {
    std::apply(
        [&](const auto &...values) {
          if constexpr (ConfigConstructor<Concrete,
                                          typename Contract::Args>::with_config)
            kernel_ = std::make_unique<Concrete>(attrs.get(), values...);
          else
            kernel_ = std::make_unique<Concrete>(values...);
        },
        args);
    if constexpr (Qualified)
      kernel_->initialize_config(attrs.get(), slot);
    else
      kernel_->set_config(attrs.get());
    if constexpr (!Qualified)
      kernel_->bind_imported_context(context);
  }
  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }
  bool capture_safe() const override { return kernel_->capture_safe(); }
  void reset_legacy_owner() noexcept { kernel_->clear_handle_snapshot(); }
  void update_legacy_configuration(std::unique_ptr<Config> update) noexcept {
    kernel_->replace_config_snapshot(std::move(update));
  }
  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    kernel_->bind_imported_context(ctx);
    // Fixed-source qualification permits inlining the exact native body.
    // Unqualified providers retain the Key's formal overload selection.
    execute_native<Key, Concrete, Contract, Qualified>(*kernel_, args);
  }
  void execute_legacy(const Context &context, const typename Family::Args &args,
                      const typename Family::InvocationState &state) {
    // The original prepared object defines which live arguments it accepts,
    // ignores, or rejects. CanMake is a constructor query, not an execution
    // query: a short invocation may be valid without a short constructor.
    // Only the manifest-qualified binding reaches this channel. Strict typed
    // Plan::run and unqualified providers keep their full execution validation.
    Family::visit(args, [&](auto tag, const auto &values) {
      using Invocation = typename decltype(tag)::type;
      const bool legacy_object =
          state.mode == InvocationState::Mode::LegacyObject;
      // The original instance replaces its saved Handle and execution fields
      // before entering the Key's argument validation. Retain that ownership
      // timing even when the subsequent validation rejects the invocation.
      if (legacy_object)
        kernel_->bind_legacy_context(context, state);
      auto valid = Invocation::validate_binding(context, values);
      if (!valid)
        throw std::invalid_argument(valid.reason);
      if (!legacy_object)
        kernel_->bind_imported_context(context);
      execute_native<Key, Concrete, Invocation, true>(*kernel_, values);
    });
  }

private:
  std::unique_ptr<Concrete> kernel_;
};

template <class Contract>
using Qualification =
    std::function<Support(const Context &, const typename Contract::Args &,
                          const typename Contract::Attrs &)>;

template <class Key, class Concrete, class Contract, bool Qualified = false>
void add_overload(sdk::Registry &registry, const std::string &op_name,
                  const std::string &provider_id, Device::Type device,
                  std::size_t slot,
                  Qualification<Contract> qualification = {}) {
  if constexpr (ConfigConstructor<Concrete,
                                  typename Contract::Args>::with_config ||
                ConfigConstructor<Concrete, typename Contract::Args>::plain) {
    const auto id = provider_id + ":" + Contract::hash;
    sdk::Provider<Contract> provider;
    provider.id = id;
    provider.contract_hash = Contract::hash;
    provider.supports = [device, qualification](const Context &ctx,
                                                const auto &args,
                                                const auto &attrs) {
      if (ctx.device.type() != device)
        return Support::No("wrong provider device");
      if (qualification)
        return qualification(ctx, args, attrs);
      return std::apply(
          [&](const auto &...values) {
            return supports_config<Concrete>(0, attrs.get(), values...);
          },
          args);
    };
    provider.prepare = [slot](const Context &context, const auto &args,
                              const auto &attrs) {
      return std::make_unique<
          ImportedKernel<Key, Concrete, Contract, Qualified>>(context, args,
                                                              attrs, slot);
    };
    registry.add<Contract>(std::move(provider));
    registry.add_legacy_route(op_name, Contract::key, device, slot, id,
                              Qualified);
  }
}
template <class Key, class Concrete, class Contract>
void add_overload(sdk::Registry &registry, const std::string &op_name,
                  const std::string &id, Device::Type device, std::size_t slot,
                  LegacyInterfaceOnly) {
  Qualification<Contract> qualified = [](const Context &, const auto &args,
                                         const auto &attrs) {
    return std::apply(
        [&](const auto &...values) {
          return imported_supports_config<Concrete>(0, attrs.get(), values...);
        },
        args);
  };
  // This tag is emitted only for the manifest-locked migration package. Its
  // complete native overload set is reviewed and tested with the fixed source.
  add_overload<Key, Concrete, Contract, true>(registry, op_name, id, device,
                                              slot, qualified);
}
} // namespace infini::ops::compat
