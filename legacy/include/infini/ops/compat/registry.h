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
  using ProviderRef = Registry::ProviderRef;
  using LegacySelectionError = sdk::LegacySelectionError;
  template <class Contract> using Plan = sdk::Plan<Contract>;
  struct Binding {
    std::shared_ptr<const void> factory;
    bool pinned_configuration = false;
  };
  struct Route {
    ProviderRef provider;
    std::shared_ptr<Binding> binding;
  };
  struct RouteLocation {
    const Route *dynamic = nullptr;
    const fixed_routes::Route *constant = nullptr;
  };
  struct SelectedRoute {
    ProviderRef provider;
    const std::shared_ptr<Binding> *binding = nullptr;
    explicit operator bool() const { return bool(provider); }
  };

public:
  // New legacy declarations expose precisely one product slot. Resolve it
  // through the typed registry, never through provider insertion order.
  template <class Contract>
  static std::string typed_default(Device::Type device) {
    const auto &registry = sdk::global_registry();
    try {
      return registry.default_id<Contract>(device);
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
    auto *profile = registry.edit_profile<Routes>();
    const auto view = catalog.view();
    const auto all = view.all();
    std::vector<Binding *> pinned;
    for (auto route = all.begin; route != all.end; ++route) {
      if (route->op.empty() || route->slot == static_cast<std::size_t>(-1))
        throw std::invalid_argument("incomplete fixed legacy route descriptor");
      const auto provider = registry.registration(route->provider);
      if (!provider.fixed() || !provider.matches(registry, route->contract))
        throw std::invalid_argument("legacy route has no matching typed provider");
      if ((route != all.begin && route->key() == (route - 1)->key()) ||
          (profile && profile->contains(route->contract, route->device, route->slot)))
        throw std::invalid_argument("duplicate legacy device/slot route");
      if (profile) {
        const auto binding = profile->by_provider.find(provider.identity());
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
      registry.install_profile(std::move(owned));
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
    auto *current = registry.edit_profile<Routes>();
    const auto registration = registry.registration(provider);
    if (!registration || !registration.matches(registry, contract))
      throw std::invalid_argument("legacy route has no matching typed provider");
    if (factory_contract && !registration.matches(registry, contract, factory_contract))
      throw std::invalid_argument("legacy object factory belongs to another contract");
    auto &profile = current ? *current : registry.install_profile(std::make_unique<Routes>());
    if (profile.contains(contract, device, slot))
      throw std::invalid_argument("duplicate legacy device/slot route");
    auto &routes = profile.by_contract[contract];
    const auto key = std::make_pair(device, slot);
    auto owner = profile.by_provider.find(registration.identity());
    if (owner == profile.by_provider.end())
      owner = profile.by_provider.emplace_hint(owner, registration.identity(), std::make_shared<Binding>());
    auto &binding = owner->second;
    if (factory && binding->factory)
      throw std::invalid_argument("duplicate legacy object factory for provider");
    routes.emplace(key, Route{registration, binding});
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
    return legacy_view<Contract>(registry).visit(
        device, slot, [](RouteLocation) { return true; });
  }
  template <class Contract>
  static bool configuration_qualified(const Registry &registry,
                                      Device::Type device,
                                      std::size_t slot) {
    bool any = false;
    const auto disqualified = legacy_view<Contract>(registry).visit(
        device, slot, [&](RouteLocation route) {
      any = true;
      if (route.dynamic)
        return !route.dynamic->binding->pinned_configuration;
      const auto fixed = registry.registration(route.constant->provider);
      const auto *binding = binding_overlay(registry, fixed.identity());
      return binding && !(*binding)->pinned_configuration;
    });
    return any && !disqualified;
  }
  static std::vector<std::size_t> indices(const Registry &registry,
                                          const std::string &op,
                                          Device::Type device) {
    const auto *profile = registry.profile<Routes>();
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
    return legacy_view<Contract>(registry).slot_active(device, slot);
  }
  template <class Contract>
  static Policy policy(const Registry &registry, const Context &context,
                        const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs, std::size_t slot) {
    const auto selected =
        select_legacy_provider<Contract>(registry, context, args, attrs, slot);
    // The selector already checked the holder's exact contract type.
    return Policy{selected.provider.template typed<Contract>(registry).value.id};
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
  static const std::shared_ptr<Binding> *binding_overlay(
      const Registry &registry, const void *fixed) {
    const auto *profile = registry.profile<Routes>();
    const auto found = profile->by_provider.find(fixed);
    return found == profile->by_provider.end() ? nullptr : &found->second;
  }
  static SelectedRoute resolve_provider(const Registry &registry, RouteLocation route) {
    if (route.dynamic)
      return {route.dynamic->provider, &route.dynamic->binding};
    auto provider = registry.registration(route.constant->provider);
    return {provider, binding_overlay(registry, provider.identity())};
  }

  template <class Contract, class Finish>
  static auto prepare_route(const Registry &registry, const Context &context,
                            const typename Contract::Args &args,
                            const typename Contract::Attrs &attrs, std::size_t slot,
                            bool borrowed, Finish finish) {
    SelectedRoute route;
    return registry.prepare_from_profile<Contract>(context, args, attrs,
        [&](auto supports) {
          try {
            route = select_legacy_provider<Contract>(registry, context, args, attrs, slot, supports);
          } catch (const LegacySelectionError &error) {
            throw std::invalid_argument(error.what());
          }
          return route.binding ? (*route.binding)->factory : std::shared_ptr<const void>{};
        },
        [&](const auto &owner, auto prepare) {
          const auto *binding = route.binding ? route.binding->get() : nullptr;
          const auto *factory = binding ? binding->factory.get() : nullptr;
          return finish(prepare, borrowed && (!binding || binding->pinned_configuration),
                        factory, owner);
        });
  }

  template <class Contract, class Fallback>
  static auto prepare_legacy_owner(const Registry &registry, const Context &context,
                            const typename Contract::Args &args,
                            const typename Contract::Attrs &attrs,
                            std::size_t slot, bool borrowed, Fallback &&fallback)
      -> std::unique_ptr<typename LegacyOwnerFactory<Contract>::Owner> {
    return prepare_route<Contract>(registry, context, args, attrs, slot, borrowed,
        [&](auto prepare, bool object_only, const void *raw, const auto &owner)
            -> std::unique_ptr<typename LegacyOwnerFactory<Contract>::Owner> {
          const auto *factory = static_cast<const LegacyOwnerFactory<Contract> *>(raw);
          if (object_only && factory && factory->create) {
            auto object = factory->create(owner, context, args, attrs);
            if (!object)
              throw std::runtime_error("provider returned a null legacy object");
            return object;
          }
          return std::forward<Fallback>(fallback)(prepare(object_only));
        });
  }
  template <class Contract>
  static Plan<Contract> prepare_legacy_impl(const Registry &registry,
                                     const Context &context,
                                     const typename Contract::Args &args,
                                     const typename Contract::Attrs &attrs,
                                     std::size_t slot, bool borrowed) {
    return prepare_route<Contract>(registry, context, args, attrs, slot, borrowed,
        [](auto prepare, bool object_only, const void *, const auto &) {
          return prepare(object_only);
        });
  }

  template <class Contract, sdk::detail::LegacyRejection Rejection =
                               sdk::detail::LegacyRejection::Throw, class Check = std::nullptr_t>
  static SelectedRoute select_legacy_provider(
      const Registry &registry,
      const Context &context, const typename Contract::Args &args,
      const typename Contract::Attrs &attrs, std::size_t slot, Check check = nullptr) {
    const auto view = legacy_view<Contract>(registry);
    if (slot != static_cast<std::size_t>(-1) &&
        !view.slot_active(context.device.type(), slot))
      return reject_legacy_provider<Rejection>(
          "requested operator implementation is not active");
    return select_active_legacy_provider<Contract, Rejection>(registry, view, context, args,
                                                              attrs, slot, check);
  }
  template <sdk::detail::LegacyRejection Rejection>
  static SelectedRoute reject_legacy_provider(const char *reason) {
    if constexpr (Rejection == sdk::detail::LegacyRejection::Throw)
      throw LegacySelectionError(reason);
    return {};
  }
  template <class Contract, sdk::detail::LegacyRejection Rejection, class Check = std::nullptr_t>
  static SelectedRoute select_active_legacy_provider(
                                const Registry &registry, const LegacyView &view,
                                const Context &context,
                                const typename Contract::Args &args,
                                const typename Contract::Attrs &attrs,
                                std::size_t slot, Check check = nullptr) {
    const auto automatic = slot == static_cast<std::size_t>(-1);
    SelectedRoute selected;
    bool queried = false;
    view.visit(context.device.type(), slot, [&](RouteLocation route) {
      queried = true;
      const auto candidate = resolve_provider(registry, route);
      const bool supported = [&] {
        if constexpr (std::is_same_v<Check, std::nullptr_t>) {
          const auto &provider = candidate.provider.typed<Contract>(registry);
          return (!provider.value.device || *provider.value.device == context.device.type()) &&
                 provider.value.supports(context, args, attrs);
        } else {
          return check(candidate.provider);
        }
      }();
      if (supported) {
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
    if (const auto *profile = registry.profile<Routes>()) {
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
