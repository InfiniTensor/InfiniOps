#pragma once
#include <infini/ops/compat/contract.h>
#include <infini/ops/compat/native_execute.h>
#include <optional>

namespace infini::ops::compat {
// Native invocation checks, when present, also apply to projected calls.
// They describe semantic restrictions, never the tuning implementation.
template <class C, class Args>
auto projection_allowed(int, const C &kernel, const Args &args, bool invocation)
    -> decltype(kernel.accepts_projection(args, invocation)) {
  return kernel.accepts_projection(args, invocation);
}
template <class C, class Args>
bool projection_allowed(long, const C &, const Args &, bool) { return true; }

// Different constructors may share an execution signature only when the
// compatibility mapping declares how the omitted attributes are supplied.
template <class From, class To>
inline constexpr bool projects_invocation = std::is_same_v<From, To>;

// Specializations are generated only for a private package whose exact
// compatibility projection has been qualified. Empty elsewhere (EBO).
template <class Concrete, class Contract> struct ProjectedRoute {
  static constexpr bool available = false;
  // Keep dependent base lookup well-formed for device compiler frontends
  // that inspect members of the discarded execution branch.
  static constexpr bool route = false;
  template <class T> bool submit(const Context &, const T &) const { return false; }
};
// Only a manifest-pinned imported implementation may request the exact old
// ProviderSupports fallback. New providers must supply a real query.
struct LegacyInterfaceOnly {};
inline constexpr LegacyInterfaceOnly legacy_interface_only{};
// Separate explicit storage qualification: only the audited native assembly
// emits this tag. It does not widen support or change provider selection.
struct LegacyFusedObject {};
inline constexpr LegacyFusedObject legacy_fused_object{};
template <class Qualification>
Qualification canonical_qualification(Qualification value) {
  return value;
}
inline LegacyInterfaceOnly canonical_qualification(LegacyFusedObject) {
  // Modern views keep the ordinary strict Plan and do not acquire this
  // private legacy object factory.
  return legacy_interface_only;
}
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
auto imported_plain_rejection(int, const Args &...args)
    -> decltype(Concrete::supports(args...), static_cast<const char *>(nullptr)) {
  return Concrete::supports(args...) ? nullptr : "provider rejected metadata";
}
template <class Concrete, class... Args>
const char *imported_plain_rejection(long, const Args &...) {
  return nullptr;
}
template <class Concrete, class... Args>
auto imported_config_rejection(int, const Config &config, const Args &...args)
    -> decltype(Concrete::supports(config, args...),
                static_cast<const char *>(nullptr)) {
  return Concrete::supports(config, args...)
             ? nullptr
             : "provider rejected typed configuration or metadata";
}
template <class Concrete, class... Args>
const char *imported_config_rejection(long, const Config &config,
                                      const Args &...args) {
  if (config.requires_config_aware_provider())
    return "provider does not consume typed configuration";
  return imported_plain_rejection<Concrete>(0, args...);
}
template <class Concrete, class... Args>
Support imported_supports_config(int, const Config &config,
                                 const Args &...args) {
  const auto *reason = imported_config_rejection<Concrete>(0, config, args...);
  return reason ? Support::No(reason) : Support::Yes();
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
      private ProjectedRoute<Concrete, Contract>,
      public ImportedExecutionBinding<
          ImportedKernel<Key, Concrete, Contract, Qualified>,
          typename Contract::ExecutionFamily, Qualified> {
public:
  using Family = typename Contract::ExecutionFamily;
  using Projection = ProjectedRoute<Concrete, Contract>;
  ImportedKernel(const Context &context, const typename Contract::Args &args,
                 const typename Contract::Attrs &attrs, std::size_t slot) {
    std::apply(
        [&](const auto &...values) {
          if constexpr (ConfigConstructor<Concrete,
                                          typename Contract::Args>::with_config)
            kernel_.emplace(attrs.get(), values...);
          else
            kernel_.emplace(values...);
        },
        args);
    if constexpr (Qualified)
      kernel_->initialize_config(attrs.get(), slot);
    else
      kernel_->set_config(attrs.get());
    if constexpr (!Qualified)
      kernel_->bind_imported_context(context);
    if constexpr (Qualified && Projection::available) {
      // The generated projection still checks the resolved product slot.
      // Calling the numeric setter, including with zero, always pins it.
      const auto &config = attrs.get();
      if ((config.is_product_default() || config.needs_implementation_resolution()) &&
          attrs.preparation() != Preparation::Other &&
          sdk::global_registry().has_selector<typename Projection::View>(context.device.type()) &&
          projection_allowed(0, *kernel_, args, false))
        Projection::bind(context, args, attrs.preparation(), kernel_->capture_safe(), slot, attrs.get());
    }
  }
  // Registry owns this wrapper at a stable heap address. Construct Concrete
  // directly inside it; never move a native object's internal handles/state.
  ImportedKernel(const ImportedKernel &) = delete;
  ImportedKernel &operator=(const ImportedKernel &) = delete;
  ImportedKernel(ImportedKernel &&) = delete;
  ImportedKernel &operator=(ImportedKernel &&) = delete;
  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }
  bool capture_safe() const override { return kernel_->capture_safe(); }
  typename sdk::Kernel<Contract>::ExecutionBinding *
  prepared_execution_binding() noexcept override {
    if constexpr (Qualified)
      return this;
    else
      return nullptr;
  }
  void reset_legacy_owner() noexcept { kernel_->clear_handle_snapshot(); }
  void update_legacy_configuration(std::unique_ptr<Config> update) noexcept {
    if constexpr (Qualified && Projection::available)
      Projection::disable();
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
      if constexpr (Qualified && Projection::available &&
                    projects_invocation<Contract, Invocation>) {
        if (Projection::route && projection_allowed(0, *kernel_, values, true) &&
            Projection::submit(context, values)) return;
      }
      execute_native<Key, Concrete, Invocation, true>(*kernel_, values);
    });
  }

private:
  std::optional<Concrete> kernel_;
};

// The first base outlives both the public facade's pending Handle owner and
// every member. A Registry may disappear before any of these destructors run.
class INFINIOPS_INTERNAL LegacyProviderAnchor {
protected:
  explicit LegacyProviderAnchor(std::shared_ptr<const sdk::ProviderBase> value)
      : anchor_(std::move(value)) {}

private:
  std::shared_ptr<const sdk::ProviderBase> anchor_;
};

// Private compatibility storage adapter, not an sdk::Plan. Only an explicitly
// qualified factory may create it. Selection, preparation and binding execution
// use the same Registry helpers and ImportedKernel as the ordinary Plan path.
template <class Key, class Concrete, class Contract>
class INFINIOPS_INTERNAL FusedOperator final : private LegacyProviderAnchor,
                                               public Operator<Key> {
  using Family = typename Contract::ExecutionFamily;
  using Imported = ImportedKernel<Key, Concrete, Contract, true>;
  static_assert(std::is_same_v<typename Family::OwnerInterface, Operator<Key>>,
                "fused owner must match the exact operator family");
  class EmbeddedState final : public StoredExecution<Family> {
  public:
    EmbeddedState(Imported &kernel, Device device)
        : StoredExecution<Family>(device), kernel_(kernel),
          binding_(kernel.prepared_execution_binding()),
          workspace_(kernel.workspace_size_in_bytes()) {
      if (!binding_)
        throw std::invalid_argument("fused kernel has no family binding");
    }
    EmbeddedState(const EmbeddedState &) = delete;
    EmbeddedState(EmbeddedState &&) = delete;
    EmbeddedState &operator=(const EmbeddedState &) = delete;
    EmbeddedState &operator=(EmbeddedState &&) = delete;
    bool has_binding() const override { return true; }
    std::size_t workspace_size_in_bytes() const override {
      return kernel_.workspace_size_in_bytes();
    }
    bool capture_safe() const override { return kernel_.capture_safe(); }
    void reset_owner() noexcept override { binding_->reset_owner(); }
    void
    update_configuration(typename Family::ConfigurationUpdate value) override {
      binding_->update_configuration(std::move(value));
    }
    void run_binding(const Context &ctx, const typename Family::Args &args,
                     const typename Family::InvocationState &state) override {
      sdk::detail::run_prepared_binding<Family>(
          binding_, this->prepared_device(), workspace_, ctx, args, state);
    }

  private:
    Imported &kernel_;
    sdk::PreparedExecutionBinding<Family> *binding_;
    std::size_t workspace_;
  };

public:
  FusedOperator(std::shared_ptr<const sdk::ProviderBase> anchor,
                const Context &context, const typename Contract::Args &args,
                const typename Contract::Attrs &attrs, std::size_t slot)
      : LegacyProviderAnchor(std::move(anchor)),
        kernel_(context, args, attrs, slot), state_(kernel_, context.device) {
    this->bind_member_state(state_);
  }
  FusedOperator(const FusedOperator &) = delete;
  FusedOperator(FusedOperator &&) = delete;
  FusedOperator &operator=(const FusedOperator &) = delete;
  FusedOperator &operator=(FusedOperator &&) = delete;

private:
  Imported kernel_;
  EmbeddedState state_;
};

template <class Contract>
using Qualification =
    std::function<Support(const Context &, const typename Contract::Args &,
                          const typename Contract::Attrs &)>;

template <class Key, class Concrete, class Contract, bool Qualified>
sdk::Provider<Contract> make_imported_provider(
    std::string id, Device::Type device, std::size_t slot,
    const Qualification<Contract> &qualification) {
  sdk::Provider<Contract> provider;
  provider.id = std::move(id);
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
        ImportedKernel<Key, Concrete, Contract, Qualified>>(context, args, attrs, slot);
  };
  return provider;
}

template <class Key, class Concrete, class Contract, bool Qualified = false,
          bool Fused = false>
void add_overload(sdk::Registry &registry, const std::string &op_name,
                  const std::string &provider_id, Device::Type device,
                  std::size_t slot,
                  Qualification<Contract> qualification = {}) {
  if constexpr (ConfigConstructor<Concrete,
                                  typename Contract::Args>::with_config ||
                ConfigConstructor<Concrete, typename Contract::Args>::plain) {
    const auto id = provider_id + ":" + Contract::hash;
    registry.add<Contract>(
        make_imported_provider<Key, Concrete, Contract, Qualified>(
            id, device, slot, qualification));
    if constexpr (Fused) {
      static_assert(Qualified,
                    "fused storage requires pinned native qualification");
      LegacyRegistry::add_owned_route<Contract>(
          registry, op_name, device, slot, id, Qualified,
          [slot](std::shared_ptr<const sdk::ProviderBase> anchor,
                 const Context &context, const auto &args,
                 const auto &attrs) -> std::unique_ptr<Operator<Key>> {
            return std::make_unique<FusedOperator<Key, Concrete, Contract>>(
                std::move(anchor), context, args, attrs, slot);
          });
    } else {
      LegacyRegistry::add_route(registry, op_name, Contract::key, device, slot,
                                id, Qualified);
    }
  }
}
template <class Concrete, class Contract>
Qualification<Contract> pinned_import_qualification() {
  return [](const Context &, const auto &args, const auto &attrs) {
    return std::apply(
        [&](const auto &...values) {
          const auto *reason =
              imported_config_rejection<Concrete>(0, attrs.get(), values...);
          if (!reason)
            return Support::Yes();
          return attrs.report_provider_rejection() ? Support::No(reason)
                                                   : Support{false, {}};
        },
        args);
  };
}

template <class Key, class Concrete, class Contract, bool Fused>
void add_pinned_overload(sdk::Registry &registry, const std::string &op_name,
                         const std::string &id, Device::Type device,
                         std::size_t slot) {
  const auto qualified = pinned_import_qualification<Concrete, Contract>();
  // This tag is emitted only for the manifest-locked migration package. Its
  // complete native overload set is reviewed and tested with the fixed source.
  add_overload<Key, Concrete, Contract, true, Fused>(registry, op_name, id,
                                                     device, slot, qualified);
}
template <class Key, class Concrete, class Contract>
void add_overload(sdk::Registry &registry, const std::string &op_name,
                  const std::string &id, Device::Type device, std::size_t slot,
                  LegacyInterfaceOnly) {
  add_pinned_overload<Key, Concrete, Contract, false>(registry, op_name, id,
                                                      device, slot);
}
template <class Key, class Concrete, class Contract>
void add_overload(sdk::Registry &registry, const std::string &op_name,
                  const std::string &id, Device::Type device, std::size_t slot,
                  LegacyFusedObject) {
  add_pinned_overload<Key, Concrete, Contract, true>(registry, op_name, id,
                                                     device, slot);
}
} // namespace infini::ops::compat
