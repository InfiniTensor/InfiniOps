#pragma once
#include <infini/ops/compat/fixed_routes.h>
#include <infini/ops/provider_sdk.h>

namespace infini::ops::sdk {
// Preserve public invalid_argument classification while distinguishing factory
// rejection from exceptions thrown by a provider's capability query.
class LegacySelectionError : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

namespace detail {
enum class LegacyRejection { Throw, Return };
} // namespace detail
} // namespace infini::ops::sdk

namespace infini::ops::compat {
template <class Contract, class = void> struct LegacyOwnerFactory {};
template <class Contract>
struct LegacyOwnerFactory<
    Contract, std::void_t<typename Contract::ExecutionFamily::OwnerInterface>> {
  using Owner = typename Contract::ExecutionFamily::OwnerInterface;
  using Create = std::function<std::unique_ptr<Owner>(
      std::shared_ptr<const sdk::ProviderBase>, const Context &,
      const typename Contract::Args &, const typename Contract::Attrs &)>;
  Create create;
};

// Compatibility routing refers to the same immutable typed Provider holders
// owned by Registry. A route is an index, and live eligibility is checked
// for every legacy query.
class LegacyRegistry {
  struct LegacyView;

  using Registry = sdk::Registry;
  using ProviderBase = sdk::ProviderBase;
  using FixedProvider = sdk::detail::FixedProviderReference;
  using LegacySelectionError = sdk::LegacySelectionError;
  template <class Contract> using ProviderHolder = sdk::ProviderHolder<Contract>;
  template <class Contract> using Plan = sdk::Plan<Contract>;
  struct Binding {
    explicit Binding(std::shared_ptr<const ProviderBase> provider)
        : provider(std::move(provider)) {}

    std::shared_ptr<const ProviderBase> provider;
    std::shared_ptr<const void> factory;
    bool pinned_configuration = false;
    std::once_flag retain_fixed_owner;
  };
  struct Route {
    // A dynamic binding owns the provider. A fixed description refers to the
    // Registry's lazily published instance of the same typed provider.
    const ProviderBase *provider;
    std::shared_ptr<Binding> binding;
    FixedProvider fixed;
  };
  struct RouteLocation {
    const Route *dynamic = nullptr;
    const fixed_routes::Route *constant = nullptr;
  };
  struct SelectedRoute {
    const ProviderBase *provider = nullptr;
    FixedProvider fixed;
    const std::shared_ptr<Binding> *binding = nullptr;
    explicit operator bool() const { return provider != nullptr; }
  };

public:
  // New legacy declarations expose precisely one product slot. Resolve it
  // through the typed registry, never through provider insertion order.
  template <class Contract>
  static std::string typed_default(Device::Type device) {
    const auto &registry = sdk::global_registry();
    registry.require_frozen();
    try {
      return registry.select<Contract>(Context(Device(device, 0)), {})->value.id;
    } catch (const std::invalid_argument &) {
      return {};
    }
  }
  template <auto &Catalog> static void attach_fixed_routes(Registry &registry) {
    attach_fixed_catalog(registry, Catalog);
  }

  static void add_route(Registry &registry, const std::string &op,
                        const std::string &contract, Device::Type device,
                        std::size_t slot, const std::string &provider,
                        bool pinned_configuration = false) {
    add_route_impl(registry, op, contract, device, slot, provider,
                   pinned_configuration, nullptr, {});
  }
  template <class Contract>
  static void add_owned_route(Registry &registry, const std::string &op,
                              Device::Type device, std::size_t slot,
                              const std::string &provider,
                              bool pinned_configuration,
                              typename LegacyOwnerFactory<Contract>::Create create) {
    auto factory = std::make_shared<LegacyOwnerFactory<Contract>>(
        LegacyOwnerFactory<Contract>{std::move(create)});
    add_route_impl(registry, op, Contract::key, device, slot, provider,
                   pinned_configuration, &typeid(Contract), std::move(factory));
  }

private:
  template <std::size_t Size>
  static void attach_fixed_catalog(Registry &registry,
                                   const fixed_routes::Catalog<Size> &catalog) {
    registry.require_mutable();
    auto *profile = static_cast<Routes *>(registry.profile_.get());
    const auto view = catalog.view();
    const auto all = view.all();
    std::vector<Binding *> pinned;
    for (auto route = all.begin; route != all.end; ++route) {
      if (route->op.empty() || route->slot == static_cast<std::size_t>(-1))
        throw std::invalid_argument("incomplete fixed legacy route descriptor");
      const auto provider = registry.fixed_catalogs_.find_id(route->provider);
      if (!provider || provider->contract_key != route->contract)
        throw std::invalid_argument("legacy route has no matching typed provider");
      if ((route != all.begin && route->key() == (route - 1)->key()) ||
          (profile && profile->contains(route->contract, route->device, route->slot)))
        throw std::invalid_argument("duplicate legacy device/slot route");
      if (profile) {
        const auto binding = profile->by_provider.find(provider.descriptor);
        if (binding != profile->by_provider.end())
          pinned.push_back(binding->second.get());
      }
    }
    if (!all.begin)
      return;
    if (!profile) {
      auto owned = std::make_unique<Routes>();
      owned->fixed_catalogs.push_back(view);
      profile = owned.get();
      registry.profile_ = std::move(owned);
    } else {
      profile->fixed_catalogs.push_back(view);
    }
    for (auto *binding : pinned)
      binding->pinned_configuration = true;
  }

  static void add_route_impl(Registry &registry, const std::string &op,
                             const std::string &contract, Device::Type device,
                             std::size_t slot, const std::string &provider,
                             bool pinned_configuration,
                             const std::type_info *factory_contract,
                             std::shared_ptr<const void> factory) {
    registry.require_mutable();
    const auto found = registry.providers_.find(provider);
    const auto fixed = found == registry.providers_.end()
                           ? registry.fixed_catalogs_.find_id(provider)
                           : FixedProvider{};
    const auto *dynamic = found == registry.providers_.end() ? nullptr : found->second.get();
    if (fixed ? fixed->contract_key != contract
              : (!dynamic || dynamic->contract_key() != contract))
      throw std::invalid_argument(
          "legacy route has no matching typed provider");
    if (factory_contract &&
        (fixed ? fixed->contract_type() : dynamic->contract_type()) !=
            std::type_index(*factory_contract))
      throw std::invalid_argument(
          "legacy object factory belongs to another contract");
    if (!registry.profile_)
      registry.profile_ = std::make_unique<Routes>();
    auto &profile = *static_cast<Routes *>(registry.profile_.get());
    if (profile.contains(contract, device, slot))
      throw std::invalid_argument("duplicate legacy device/slot route");
    auto &routes = profile.by_contract[contract];
    const auto key = std::make_pair(device, slot);
    const void *identity = fixed ? static_cast<const void *>(fixed.descriptor)
                                 : static_cast<const void *>(dynamic);
    auto owner = profile.by_provider.find(identity);
    if (owner == profile.by_provider.end()) {
      auto allocated = std::make_shared<Binding>(
          fixed ? std::shared_ptr<const ProviderBase>{} : found->second);
      owner = profile.by_provider.emplace_hint(owner, identity, std::move(allocated));
    }
    auto &binding = owner->second;
    if (factory && binding->factory)
      throw std::invalid_argument("duplicate legacy object factory for provider");
    routes.emplace(key, Route{dynamic, binding, fixed});
    profile.by_operator[op][device].push_back(slot);
    // Multiple slots for one provider share the last registered qualification.
    binding->pinned_configuration = pinned_configuration;
    if (factory)
      binding->factory = std::move(factory);
  }

public:
  template <class Contract>
  static bool has_route(const Registry &registry, Device::Type device,
                        std::size_t slot) {
    registry.require_frozen();
    return legacy_view<Contract>(registry).visit(
        device, slot, [](RouteLocation) { return true; });
  }
  template <class Contract>
  static bool configuration_qualified(const Registry &registry,
                                      Device::Type device,
                                      std::size_t slot) {
    registry.require_frozen();
    bool any = false;
    const auto disqualified = legacy_view<Contract>(registry).visit(
        device, slot, [&](RouteLocation route) {
      any = true;
      if (route.dynamic)
        return !route.dynamic->binding->pinned_configuration;
      const auto fixed = registry.fixed_catalogs_.find_id(route.constant->provider);
      const auto *binding = binding_overlay(registry, fixed.descriptor);
      return binding && !(*binding)->pinned_configuration;
    });
    return any && !disqualified;
  }
  static std::vector<std::size_t> indices(const Registry &registry,
                                          const std::string &op,
                                          Device::Type device) {
    registry.require_frozen();
    const auto *profile = static_cast<const Routes *>(registry.profile_.get());
    if (!profile)
      return {};
    std::vector<std::size_t> result;
    const auto found = profile->by_operator.find(op);
    if (found != profile->by_operator.end()) {
      const auto dev = found->second.find(device);
      if (dev != found->second.end())
        result = dev->second;
    }
    const auto fixed = profile->fixed.for_operator(op);
    for (auto row = fixed.begin; row != fixed.end; ++row)
      if (row->device == device)
        result.push_back(row->slot);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
  }
  // Operator-wide membership, including slots that expose another overload.
  // Capability checks need a fresh query, not a copied/sorted public list.
  template <class Contract>
  static bool slot_active(const Registry &registry, Device::Type device,
                          std::size_t slot) {
    registry.require_frozen();
    return legacy_view<Contract>(registry).slot_active(device, slot);
  }
  template <class Contract>
  static Policy policy(const Registry &registry, const Context &context,
                        const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs, std::size_t slot) {
    const auto selected =
        select_legacy_provider<Contract>(registry, context, args, attrs, slot);
    // The selector already checked the holder's exact contract type.
    return Policy{static_cast<const ProviderHolder<Contract> *>(selected.provider)->value.id};
  }
  // Reuse the result of this one synchronous supports/selection pass. Never
  // retain an automatic winner or a capability result across public queries.
  // Keep the legacy order: support first, structural validation second.
  template <class Contract, sdk::detail::LegacyRejection Rejection =
                               sdk::detail::LegacyRejection::Throw>
  static Support can_prepare(const Registry &registry, const Context &context,
                             const typename Contract::Args &args,
                             const typename Contract::Attrs &attrs,
                             std::size_t slot) {
    const auto selected = select_legacy_provider<Contract, Rejection>(
        registry, context, args, attrs, slot);
    if (!selected)
      return {false, {}};
    return Contract::validate(context, args, attrs, false);
  }
  // Immediate legacy preparation reuses the typed selection from this very
  // query. No token, live argument, automatic winner or supports result escapes
  // this call. Ordinary strict preparation continues to use prepare().
  template <class Contract>
  static Plan<Contract> prepare(const Registry &registry, const Context &context,
                                const typename Contract::Args &args,
                                const typename Contract::Attrs &attrs,
                                std::size_t slot) {
    return prepare_legacy_impl<Contract>(registry, context, args, attrs, slot,
                                         false);
  }

private:
  template <class Contract>
  struct PreparedRoute {
    std::shared_ptr<const ProviderHolder<Contract>> provider;
    const void *factory;
    bool pinned;
  };
  static const std::shared_ptr<Binding> *binding_overlay(
      const Registry &registry, const sdk::detail::FixedProviderDescriptor *fixed) {
    const auto *profile = static_cast<const Routes *>(registry.profile_.get());
    const auto found = profile->by_provider.find(fixed);
    return found == profile->by_provider.end() ? nullptr : &found->second;
  }
  template <class Contract>
  static SelectedRoute resolve_provider(const Registry &registry,
                                        RouteLocation route) {
    if (route.dynamic && !route.dynamic->fixed)
      return {route.dynamic->provider, {}, &route.dynamic->binding};
    const auto fixed = route.dynamic ? route.dynamic->fixed
                                     : registry.fixed_catalogs_.find_id(route.constant->provider);
    if (fixed->contract_type() != std::type_index(typeid(Contract)))
      throw std::invalid_argument("provider belongs to another contract");
    return {fixed.get().get(), fixed,
            route.dynamic ? &route.dynamic->binding : binding_overlay(registry, fixed.descriptor)};
  }
  template <class Contract>
  static std::shared_ptr<const ProviderHolder<Contract>>
  retain_provider(const SelectedRoute &route) {
    const auto *typed = static_cast<const ProviderHolder<Contract> *>(route.provider);
    if (!route.fixed)
      return {*route.binding, typed};
    const auto &provider = route.fixed.get();
    if (!route.binding)
      return {provider, typed};
    // The provider is fully constructed before entering this once section.
    // The assignment cannot throw. The alias keeps the binding, optional
    // factory and typed holder alive, just as a dynamic route does.
    std::call_once((*route.binding)->retain_fixed_owner, [&]() noexcept {
      (*route.binding)->provider = provider;
    });
    return {*route.binding, typed};
  }
  template <class Contract>
  static PreparedRoute<Contract> select_and_validate_legacy(
      const Registry &registry, const Context &context,
      const typename Contract::Args &args,
      const typename Contract::Attrs &attrs, std::size_t slot) {
    SelectedRoute route;
    try {
      route = select_legacy_provider<Contract>(registry, context, args, attrs, slot);
    } catch (const LegacySelectionError &error) {
      throw std::invalid_argument(error.what());
    }
    // A prepared object can outlive Registry. Alias the binding so both the
    // provider and any resources captured by the old factory remain alive.
    const auto *binding = route.binding ? route.binding->get() : nullptr;
    PreparedRoute<Contract> selected{
        retain_provider<Contract>(route),
        binding ? binding->factory.get() : nullptr,
        binding ? binding->pinned_configuration : true};
    // Keep the original legacy ordering: selection/support first, structural
    // validation next, constructor last. Constructor/validation exceptions are
    // outside the selection-only normalization above, and are never retried.
    const auto valid = Contract::validate(context, args, attrs, false);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    return selected;
  }
  template <class Contract, class Fallback>
  static auto prepare_legacy_owner(const Registry &registry, const Context &context,
                            const typename Contract::Args &args,
                            const typename Contract::Attrs &attrs,
                            std::size_t slot, bool borrowed_legacy_selection,
                            Fallback &&fallback)
      -> std::unique_ptr<typename LegacyOwnerFactory<Contract>::Owner> {
    auto selected =
        select_and_validate_legacy<Contract>(registry, context, args, attrs, slot);
    const bool object_only =
        borrowed_legacy_selection && selected.pinned;
    const auto *factory = static_cast<const LegacyOwnerFactory<Contract> *>(
        selected.factory);
    if (object_only && factory && factory->create) {
      auto object = factory->create(selected.provider, context, args, attrs);
      if (!object)
        throw std::runtime_error("provider returned a null legacy object");
      return object;
    }
    // Do not manufacture an extra Plan move in the no-factory path. In
    // particular, user Metadata move/throw order remains the ordinary path's.
    auto kernel = Registry::prepare_selected_kernel<Contract>(
        selected.provider, context, args, attrs);
    return std::forward<Fallback>(fallback)(
        Plan<Contract>(std::move(selected.provider), std::move(kernel), context, args,
                       attrs, object_only));
  }
  template <class Contract>
  static Plan<Contract> prepare_legacy_impl(const Registry &registry,
                                     const Context &context,
                                     const typename Contract::Args &args,
                                     const typename Contract::Attrs &attrs,
                                     std::size_t slot,
                                     bool borrowed_legacy_selection) {
    auto selected =
        select_and_validate_legacy<Contract>(registry, context, args, attrs, slot);
    auto kernel = Registry::prepare_selected_kernel<Contract>(
        selected.provider, context, args, attrs);
    const bool object_only =
        borrowed_legacy_selection && selected.pinned;
    return Plan<Contract>(std::move(selected.provider), std::move(kernel), context, args,
                          attrs, object_only);
  }

  template <class Contract, sdk::detail::LegacyRejection Rejection =
                               sdk::detail::LegacyRejection::Throw>
  static SelectedRoute select_legacy_provider(
      const Registry &registry,
      const Context &context, const typename Contract::Args &args,
      const typename Contract::Attrs &attrs, std::size_t slot) {
    registry.require_frozen();
    const auto view = legacy_view<Contract>(registry);
    if (slot != static_cast<std::size_t>(-1) &&
        !view.slot_active(context.device.type(), slot))
      return reject_legacy_provider<Rejection>(
          "requested operator implementation is not active");
    return select_active_legacy_provider<Contract, Rejection>(registry, view, context, args,
                                                              attrs, slot);
  }
  template <sdk::detail::LegacyRejection Rejection>
  static SelectedRoute reject_legacy_provider(const char *reason) {
    if constexpr (Rejection == sdk::detail::LegacyRejection::Throw)
      throw LegacySelectionError(reason);
    return {};
  }
  template <class Contract, sdk::detail::LegacyRejection Rejection>
  static SelectedRoute select_active_legacy_provider(
                                const Registry &registry, const LegacyView &view,
                                const Context &context,
                                const typename Contract::Args &args,
                                const typename Contract::Attrs &attrs,
                                std::size_t slot) {
    const auto automatic = slot == static_cast<std::size_t>(-1);
    SelectedRoute selected;
    bool queried = false;
    view.visit(context.device.type(), slot, [&](RouteLocation route) {
      queried = true;
      const auto candidate = resolve_provider<Contract>(registry, route);
      const auto &provider = Registry::checked_holder<Contract>(*candidate.provider);
      if (provider.value.supports(context, args, attrs)) {
        selected = candidate;
        return true;
      }
      return !automatic;
    });
    if (selected)
      return selected;
    if (queried && !automatic)
      return reject_legacy_provider<Rejection>(
          "requested operator implementation does not support these parameters");
    return reject_legacy_provider<Rejection>(
        automatic
            ? "no active operator implementation supports these parameters"
            : "operator implementation has no matching interface");
  }

  // Lookup is ordered by device and slot as in the original dispatcher.
  using LegacyRoutes = std::map<std::pair<Device::Type, std::size_t>, Route>;
  using LegacySlotsByDevice = std::map<Device::Type, std::vector<std::size_t>>;
  struct LegacyView {
    const LegacyRoutes *routes = nullptr;
    const LegacySlotsByDevice *slots = nullptr;
    fixed_routes::Range<fixed_routes::Route> fixed;
    fixed_routes::Range<fixed_routes::OperatorSlot> fixed_slots;

    bool slot_active(Device::Type device, std::size_t slot) const {
      if (slots) {
        const auto found = slots->find(device);
        if (found != slots->end() &&
            std::find(found->second.begin(), found->second.end(), slot) != found->second.end())
          return true;
      }
      for (auto row = fixed_slots.begin; row != fixed_slots.end; ++row)
        if (row->device == device && row->slot == slot)
          return true;
      return false;
    }

    template <class Visit>
    bool visit(Device::Type device, std::size_t slot, Visit visit_route) const {
      const bool automatic = slot == static_cast<std::size_t>(-1);
      if (fixed.begin == fixed.end) {
        if (routes)
          for (const auto &route : *routes)
            if (route.first.first == device &&
                (automatic || route.first.second == slot) &&
                visit_route({&route.second, nullptr}))
              return true;
        return false;
      }
      const auto minimum = std::pair(device, automatic ? std::size_t(0) : slot);
      auto dynamic = routes ? routes->lower_bound(minimum) : LegacyRoutes::const_iterator{};
      auto row = fixed.begin;
      if (row != fixed.end) {
        row = std::lower_bound(row, fixed.end, minimum,
                               [](const auto &candidate, const auto &key) {
                                 return std::pair(candidate.device, candidate.slot) < key;
                               });
      }
      for (;;) {
        const bool have_dynamic =
            routes && dynamic != routes->end() && dynamic->first.first == device &&
            (automatic || dynamic->first.second == slot);
        const bool have_fixed = row != fixed.end && row->device == device &&
                                (automatic || row->slot == slot);
        if (!have_dynamic && !have_fixed)
          return false;
        if (have_fixed && (!have_dynamic || row->slot < dynamic->first.second)) {
          if (visit_route({nullptr, row++}))
            return true;
        } else if (visit_route({&(dynamic++)->second, nullptr})) {
          return true;
        }
      }
    }
  };
  template <class Contract>
  static LegacyView legacy_view(const Registry &registry) {
    struct Memo {
      std::shared_ptr<const int> identity;
      LegacyView view;
    };
    thread_local Memo memo;
    if (memo.identity == registry.cache_identity())
      return memo.view;
    LegacyView result;
    if (const auto *profile = static_cast<const Routes *>(registry.profile_.get())) {
      const auto routes = profile->by_contract.find(Contract::key);
      const auto slots = profile->by_operator.find(Contract::operator_name);
      if (routes != profile->by_contract.end())
        result.routes = &routes->second;
      if (slots != profile->by_operator.end())
        result.slots = &slots->second;
      result.fixed = profile->fixed.for_contract(Contract::key);
      result.fixed_slots = profile->fixed.for_operator(Contract::operator_name);
    }
    // Registry is frozen and non-movable. Retain its identity, not providers,
    // callbacks or resources. A later Registry cannot reuse a live identity.
    memo.view = result;
    memo.identity = registry.cache_identity();
    // Return pointer values, not a reference into mutable TLS: a live supports
    // callback may query another Registry with this same Contract recursively.
    return result;
  }
  class Routes final : public sdk::detail::RegistryProfile {
  public:
    void prepare_freeze() override {
      if (fixed_catalogs.size() == 1) {
        fixed = fixed_catalogs.front();
      } else if (!fixed_catalogs.empty()) {
        auto merged = std::make_unique<fixed_routes::MergedCatalog>(fixed_catalogs);
        fixed = merged->view();
        fixed_storage = std::move(merged);
      }
    }

    bool requires_explicit_default(std::string_view contract_key) const override {
      const auto range = fixed.for_contract(contract_key);
      return range.begin != range.end || by_contract.find(contract_key) != by_contract.end();
    }

    bool contains(std::string_view contract, Device::Type device,
                  std::size_t slot) const {
      const auto key = std::pair(device, slot);
      const auto dynamic = by_contract.find(contract);
      if (dynamic != by_contract.end() && dynamic->second.count(key))
        return true;
      for (const auto &catalog : fixed_catalogs) {
        const auto range = catalog.for_contract(contract);
        if (range.begin == range.end)
          continue;
        const auto row = std::lower_bound(
            range.begin, range.end, key, [](const auto &entry, const auto &requested) {
              return std::pair(entry.device, entry.slot) < requested;
            });
        if (row != range.end && row->device == device && row->slot == slot)
          return true;
      }
      return false;
    }

    std::vector<fixed_routes::View> fixed_catalogs;
    fixed_routes::View fixed;
    std::unique_ptr<fixed_routes::MergedCatalog> fixed_storage;
    std::map<std::string, LegacyRoutes, std::less<>> by_contract;
    std::map<std::string, LegacySlotsByDevice, std::less<>> by_operator;
    std::map<const void *, std::shared_ptr<Binding>> by_provider;
  };

public:
  template <class Contract, class MakeSelection, class ReadSlot>
  static bool can(const Registry &registry, Device device,
                  const typename Contract::Args &args, std::size_t initial_slot,
                  MakeSelection &&make_selection, ReadSlot &&read_slot) {
    constexpr auto automatic = static_cast<std::size_t>(-1);
    registry.require_frozen();
    const auto view = legacy_view<Contract>(registry);
    if (initial_slot != automatic &&
        !view.slot_active(device.type(), initial_slot))
      throw std::invalid_argument(
          "requested operator implementation is not active");
    try {
      Context context(device);
      const auto selection = std::forward<MakeSelection>(make_selection)(context);
      const auto &attrs = selection.attrs();
      const auto slot = std::forward<ReadSlot>(read_slot)();
      // A virtual configuration clone may have changed the requested slot.
      // Check a different explicit slot without repeating the initial lookup.
      if (slot != initial_slot && slot != automatic &&
          !view.slot_active(device.type(), slot))
        return false;
      const auto selected =
          select_active_legacy_provider<Contract, sdk::detail::LegacyRejection::Return>(
              registry, view, context, args, attrs, slot);
      return selected && bool(Contract::validate(context, args, attrs, false));
    } catch (const LegacySelectionError &) {
      return false;
    }
  }
  template <class Contract, class Fallback>
  static auto owner(const Registry &registry, const Context &context,
                    const typename Contract::Args &args,
                    const typename Contract::Attrs &attrs, std::size_t slot,
                    bool borrowed_selection, Fallback &&fallback) {
    return prepare_legacy_owner<Contract>(
        registry, context, args, attrs, slot, borrowed_selection,
        std::forward<Fallback>(fallback));
  }
  template <class Contract>
  static Plan<Contract> prepare_object(const Registry &registry,
                                const Context &context,
                                const typename Contract::Args &args,
                                const typename Contract::Attrs &attrs,
                                std::size_t slot, bool borrowed_selection) {
    return prepare_legacy_impl<Contract>(
        registry, context, args, attrs, slot, borrowed_selection);
  }
};
} // namespace infini::ops::compat
