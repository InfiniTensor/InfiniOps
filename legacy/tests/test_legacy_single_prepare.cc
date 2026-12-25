// Same Registry selection and preparation, without a second provider lookup.
// This checks observable failure order and exception types, not timing.
#include <infini/ops/compat/registry.h>
#include <iostream>
#include <new>
#include <stdexcept>
#include <typeinfo>

using namespace infini::ops;
namespace {
std::vector<std::string> events;
int executions = 0;
struct Contract {
  static constexpr const char *key = "test.legacy.prepare@1";
  static constexpr const char *hash = "test.legacy.prepare.fingerprint";
  static constexpr const char *operator_name = "TestLegacyPrepare";
  using Args = int;
  using Metadata = int;
  struct Attrs {
    int failure = 0;
    bool operator==(const Attrs &other) const {
      return failure == other.failure;
    }
  };
  static Metadata metadata(int value) { return value; }
  static Support validate(const Context &, int value, const Attrs &, bool) {
    events.push_back("validate");
    return value >= 0 ? Support::Yes() : Support::No("invalid metadata");
  }
};
struct Kernel final : sdk::Kernel<Contract> {
  void execute(const Context &, const int &, const Contract::Attrs &) override {
    ++executions;
  }
};
struct OtherContract : Contract {};
struct MissingOverload : Contract {
  static constexpr const char *key = "test.legacy.missing-overload@1";
};
struct OtherKernel final : sdk::Kernel<OtherContract> {
  void execute(const Context &, const int &, const Contract::Attrs &) override {
  }
};
struct CanonicalOnlyContract : Contract {
  static constexpr const char *key = "test.canonical.only@1";
  static constexpr const char *hash = "test.canonical.only.hash";
  static constexpr const char *operator_name = "CanonicalOnly";
};
struct CanonicalOnlyKernel final : sdk::Kernel<CanonicalOnlyContract> {
  void execute(const Context &, const int &,
               const CanonicalOnlyContract::Attrs &) override {
    ++executions;
  }
};
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class Exception, class F>
void rejects(F function, const char *message) {
  try {
    function();
  } catch (const Exception &error) {
    require(typeid(error) == typeid(Exception),
            "exception type was normalized incorrectly");
    require(std::string(error.what()) == message, "exception text changed");
    return;
  }
  throw std::runtime_error("expected rejection");
}
void trace(std::initializer_list<std::string> expected) {
  require(events == std::vector<std::string>(expected),
          "selection/validation/construction order changed");
  events.clear();
}
sdk::Provider<Contract> provider(std::string id, bool supports) {
  return {std::move(id), Contract::hash,
          [supports](const Context &, int value, const Contract::Attrs &) {
            const bool accepted = supports || value == 4;
            events.push_back(accepted ? "supports:yes" : "supports:no");
            return accepted ? Support::Yes() : Support::No("domain rejected");
          },
          [](const Context &, int, const Contract::Attrs &attrs)
              -> std::unique_ptr<sdk::Kernel<Contract>> {
            events.push_back("construct");
            if (attrs.failure == 1)
              throw sdk::LegacySelectionError("constructor discriminator");
            if (attrs.failure == 2)
              return {};
            return std::make_unique<Kernel>();
          },
          Device::Type::kCpu};
}
sdk::Provider<Contract>
bind_fixed(const sdk::detail::FixedProviderDescriptor &record) {
  events.push_back("bind:fixed");
  return provider(std::string(record.id), true);
}
constexpr sdk::detail::FixedProviderCatalog fixed_catalog{
    std::array{sdk::detail::FixedProviderDescriptor::describe<Contract, bind_fixed>(
        "fixed-accept", Device::Type::kCpu)}};
constexpr compat::fixed_routes::Catalog fixed_routes_catalog{
    std::array{compat::fixed_routes::Route{
        Contract::key, Contract::operator_name, "fixed-accept", Device::Type::kCpu, 7}}};
constexpr compat::fixed_routes::Catalog additional_routes_catalog{
    std::array{compat::fixed_routes::Route{
        Contract::key, Contract::operator_name, "fixed-accept", Device::Type::kCpu, 8}}};
constexpr compat::fixed_routes::Catalog invalid_route_catalog{
    std::array{compat::fixed_routes::Route{
        Contract::key, Contract::operator_name, "missing", Device::Type::kCpu, 0}}};

void fixed_legacy_route(const Context &context) {
  const auto cpu = Device::Type::kCpu;
  auto plan = [&] {
    sdk::Registry registry;
    sdk::detail::FixedProviderAccess::attach<fixed_catalog>(registry);
    registry.add(provider("dynamic-reject", false));
    compat::LegacyRegistry::add_route(registry, Contract::operator_name,
                                    Contract::key, cpu, 0, "dynamic-reject");
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::attach_fixed_routes<invalid_route_catalog>(registry); },
        "legacy route has no matching typed provider");
    compat::LegacyRegistry::attach_fixed_routes<fixed_routes_catalog>(registry);
    compat::LegacyRegistry::attach_fixed_routes<additional_routes_catalog>(registry);
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::attach_fixed_routes<fixed_routes_catalog>(registry); },
        "duplicate legacy device/slot route");
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::add_route(registry, Contract::operator_name,
                                               Contract::key, cpu, 7, "dynamic-reject"); },
        "duplicate legacy device/slot route");
    registry.template set_default<Contract>(cpu, "fixed-accept");
    registry.freeze();
    require(compat::LegacyRegistry::indices(registry, Contract::operator_name, cpu) ==
                std::vector<std::size_t>{0, 7, 8} &&
                compat::LegacyRegistry::slot_active<MissingOverload>(registry, cpu, 7) &&
                compat::LegacyRegistry::configuration_qualified<Contract>(registry, cpu, 7),
            "fixed route did not preserve legacy queries");
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::prepare<OtherContract>(registry, context, 1, {}, 7); },
        "provider belongs to another contract");
    trace({});
    require(compat::LegacyRegistry::policy<Contract>(
                registry, context, 1, {}, static_cast<std::size_t>(-1)).provider_id ==
                "fixed-accept",
            "mixed automatic route did not try slots in order");
    trace({"supports:no", "bind:fixed", "supports:yes"});
    require(bool(registry.can_prepare<Contract>(context, 1, {})),
            "default lost fixed holder");
    trace({"validate", "supports:yes"});
    auto selected = compat::LegacyRegistry::prepare<Contract>(registry, context, 1, {}, 7);
    trace({"supports:yes", "validate", "construct"});
    return selected;
  }();
  const auto before = executions;
  plan.run(context, 1);
  trace({"validate", "supports:yes"});
  require(executions == before + 1, "fixed legacy plan lost its provider after Registry destruction");

  sdk::Registry overrides;
  sdk::detail::FixedProviderAccess::attach<fixed_catalog>(overrides);
  compat::LegacyRegistry::attach_fixed_routes<fixed_routes_catalog>(overrides);
  compat::LegacyRegistry::add_route(overrides, Contract::operator_name,
                                  Contract::key, cpu, 2, "fixed-accept", false);
  const auto sentinel = static_cast<std::size_t>(-1);
  compat::LegacyRegistry::add_route(overrides, Contract::operator_name,
                                  Contract::key, cpu, sentinel, "fixed-accept", false);
  overrides.freeze();
  require(compat::LegacyRegistry::has_route<Contract>(overrides, cpu, 7) &&
              !compat::LegacyRegistry::has_route<MissingOverload>(overrides, cpu, 7) &&
              !compat::LegacyRegistry::configuration_qualified<Contract>(overrides, cpu, 7),
          "dynamic holder qualification did not apply to its fixed route");
  require(compat::LegacyRegistry::indices(overrides, Contract::operator_name, cpu) ==
              std::vector<std::size_t>{2, 7, sentinel},
          "registration treated a literal legacy slot like an automatic query");
  trace({});
}
struct PlacementRegistry {
  alignas(sdk::Registry) unsigned char bytes[sizeof(sdk::Registry)];
  sdk::Registry *value = nullptr;
  ~PlacementRegistry() { reset(); }
  void reset() {
    if (value) {
      value->~Registry();
      value = nullptr;
    }
  }
  sdk::Registry &create() {
    reset();
    value = new (bytes) sdk::Registry();
    return *value;
  }
};
} // namespace
int main() {
  try {
    const Context ctx{Device(Device::Type::kCpu)};
    fixed_legacy_route(ctx);
    executions = 0;
    sdk::Registry registry;
    registry.add(provider("reject", false));
    registry.add(provider("accept", true));
    compat::LegacyRegistry::add_route(registry, Contract::operator_name, Contract::key,
                              Device::Type::kCpu, 0, "reject");
    compat::LegacyRegistry::add_route(registry, Contract::operator_name, Contract::key,
                              Device::Type::kCpu, 1, "accept");
    // Registration of another implementation cannot replace an earlier
    // route's holder. It is not an automatic selection candidate.
    registry.add(provider("registered-after-route", true));
    rejects<std::logic_error>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, 3, {}, 1); },
        "registry must be frozen before use");
    rejects<std::logic_error>(
        [&] { compat::LegacyRegistry::can_prepare<Contract>(registry, ctx, 3, {}, 1); },
        "registry must be frozen before use");
    trace({});
    registry.freeze();
    require(compat::LegacyRegistry::slot_active<Contract>(registry, Device::Type::kCpu, 0) &&
                compat::LegacyRegistry::slot_active<Contract>(registry, Device::Type::kCpu, 1) &&
                !compat::LegacyRegistry::slot_active<Contract>(registry, Device::Type::kCpu, 7) &&
                !compat::LegacyRegistry::slot_active<Contract>(registry, Device::Type::kNvidia, 0),
            "active slot query changed operator/device membership");
    require(compat::LegacyRegistry::slot_active<MissingOverload>(registry, Device::Type::kCpu, 1),
            "operator-wide slot membership excluded another overload");
    trace({});
    require(bool(compat::LegacyRegistry::can_prepare<Contract>(registry, ctx, 3, {}, 1)),
            "supported legacy capability query failed");
    trace({"supports:yes", "validate"});
    require(bool(compat::LegacyRegistry::can_prepare<Contract>(
                registry, ctx, 3, {}, static_cast<std::size_t>(-1))),
            "automatic capability query changed candidate order");
    trace({"supports:no", "supports:yes", "validate"});
    const auto invalid_query =
        compat::LegacyRegistry::can_prepare<Contract>(registry, ctx, -1, {}, 1);
    require(!invalid_query && invalid_query.reason == "invalid metadata",
            "structural query rejection changed");
    trace({"supports:yes", "validate"});
    rejects<sdk::LegacySelectionError>(
        [&] { compat::LegacyRegistry::can_prepare<Contract>(registry, ctx, 3, {}, 0); },
        "requested operator implementation does not support these parameters");
    trace({"supports:no"});
    rejects<sdk::LegacySelectionError>(
        [&] { compat::LegacyRegistry::can_prepare<Contract>(registry, ctx, 3, {}, 7); },
        "requested operator implementation is not active");
    trace({});
    rejects<sdk::LegacySelectionError>(
        [&] { compat::LegacyRegistry::can_prepare<MissingOverload>(registry, ctx, 3, {}, 1); },
        "operator implementation has no matching interface");
    trace({});
    {
      sdk::Registry throwing;
      auto query_failure = provider("query-failure", true);
      query_failure.supports = [](const Context &, int,
                                  const Contract::Attrs &) -> Support {
        events.push_back("supports:throws");
        throw std::invalid_argument("provider capability failure");
      };
      throwing.add(std::move(query_failure));
      compat::LegacyRegistry::add_route(throwing, Contract::operator_name, Contract::key,
                               Device::Type::kCpu, 0, "query-failure");
      throwing.freeze();
      rejects<std::invalid_argument>(
          [&] { compat::LegacyRegistry::can_prepare<Contract>(throwing, ctx, 3, {}, 0); },
          "provider capability failure");
      trace({"supports:throws"});
    }
    auto plan = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 3, {}, 1);
    require(plan.provider_id() == "accept", "wrong typed provider");
    trace({"supports:yes", "validate", "construct"});
    plan.run(ctx, 3);
    trace({"validate", "supports:yes"});
    require(executions == 1, "ordinary execution checks were skipped");
    auto automatic = compat::LegacyRegistry::prepare<Contract>(
        registry, ctx, 3, {}, static_cast<std::size_t>(-1));
    require(automatic.provider_id() == "accept", "automatic order changed");
    trace({"supports:no", "supports:yes", "validate", "construct"});
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, -1, {}, 7); },
        "requested operator implementation is not active");
    trace({});
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, -1, {}, 0); },
        "requested operator implementation does not support these parameters");
    trace({"supports:no"});
    rejects<std::invalid_argument>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, -1, {}, 1); },
        "invalid metadata");
    trace({"supports:yes", "validate"});
    rejects<sdk::LegacySelectionError>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, 3, {1}, 1); },
        "constructor discriminator");
    trace({"supports:yes", "validate", "construct"});
    rejects<std::runtime_error>(
        [&] { compat::LegacyRegistry::prepare<Contract>(registry, ctx, 3, {2}, 1); },
        "provider returned a null plan");
    trace({"supports:yes", "validate", "construct"});
    // The new request changes the first provider's support. Reusing the last
    // automatic winner would silently choose the second implementation.
    auto next = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 4, {},
                                                  static_cast<std::size_t>(-1));
    require(next.provider_id() == "reject", "automatic winner was cached");
    trace({"supports:yes", "validate", "construct"});
    // Ordinary modern preparation keeps validation before provider lookup and
    // support. The legacy entry does not relax the strict public protocol.
    rejects<std::invalid_argument>(
        [&] { registry.prepare<Contract>(ctx, -1, {}, Policy{"reject"}); },
        "invalid metadata");
    trace({"validate"});
    auto strict = registry.prepare<Contract>(ctx, 3, {}, Policy{"accept"});
    trace({"validate", "supports:yes", "construct"});
    // Plans retain their selected provider after the Registry and its route
    // indices are destroyed. No raw pointer into a dead registry may escape.
    auto survivor = [&] {
      sdk::Registry temporary;
      temporary.add(provider("same-id", true));
      compat::LegacyRegistry::add_route(temporary, Contract::operator_name, Contract::key,
                                 Device::Type::kCpu, 0, "same-id", true);
      temporary.freeze();
      const auto modern = temporary.can_prepare<Contract>(ctx, 3, {});
      require(!modern && modern.reason == "no explicit default provider",
              "a legacy slot became the default for the modern interface");
      trace({"validate"});
      return compat::LegacyRegistry::prepare<Contract>(temporary, ctx, 3, {}, 0);
    }();
    trace({"supports:yes", "validate", "construct"});
    {
      sdk::Registry different;
      different.add(provider("same-id", false));
      compat::LegacyRegistry::add_route(different, Contract::operator_name, Contract::key,
                                 Device::Type::kCpu, 0, "same-id");
      different.freeze();
      rejects<std::invalid_argument>(
          [&] { compat::LegacyRegistry::prepare<Contract>(different, ctx, 3, {}, 0); },
          "requested operator implementation does not support these "
          "parameters");
      trace({"supports:no"});
      survivor.run(ctx, 3);
      trace({"validate", "supports:yes"});
    }
    // Matching textual keys alone cannot grant a typed Contract. Retain the
    // dynamic type check even though registration already resolved the ID.
    {
      sdk::Registry mismatched;
      sdk::Provider<OtherContract> other;
      other.id = "wrong-type";
      other.contract_hash = OtherContract::hash;
      other.supports = [](const Context &, const int &,
                          const OtherContract::Attrs &) {
        events.push_back("unexpected wrong-type query");
        return Support::Yes();
      };
      other.prepare = [](const Context &, const int &,
                         const OtherContract::Attrs &) {
        return std::make_unique<OtherKernel>();
      };
      mismatched.add(std::move(other));
      compat::LegacyRegistry::add_route(mismatched, Contract::operator_name, Contract::key,
                                  Device::Type::kCpu, 0, "wrong-type");
      mismatched.freeze();
      rejects<std::invalid_argument>(
          [&] { compat::LegacyRegistry::prepare<Contract>(mismatched, ctx, 3, {}, 0); },
          "provider belongs to another contract");
      trace({});
    }
    // Preserve the existing per-provider qualification rule when the same
    // holder appears in two routes. This index must not introduce a new rule.
    {
      sdk::Registry qualifications;
      qualifications.add(provider("shared-holder", true));
      compat::LegacyRegistry::add_route(qualifications, Contract::operator_name, Contract::key,
                                      Device::Type::kCpu, 0, "shared-holder",
                                      true);
      compat::LegacyRegistry::add_route(qualifications, Contract::operator_name, Contract::key,
                                      Device::Type::kCpu, 1, "shared-holder",
                                      false);
      qualifications.freeze();
      require(!compat::LegacyRegistry::configuration_qualified<Contract>(
                  qualifications, Device::Type::kCpu, 0) &&
                  !compat::LegacyRegistry::configuration_qualified<Contract>(
                      qualifications, Device::Type::kCpu, 1),
              "provider qualification changed when indexing a route");
    }
    // Both last-write directions apply to the same holder. Rejected duplicate
    // or post-freeze registration must neither mutate its flag nor add a slot.
    for (bool first_flag : {false, true}) {
      sdk::Registry qualifications;
      qualifications.add(provider("flag-boundary", true));
      compat::LegacyRegistry::add_route(qualifications, Contract::operator_name, Contract::key,
                                      Device::Type::kCpu, 0, "flag-boundary",
                                      first_flag);
      compat::LegacyRegistry::add_route(qualifications, Contract::operator_name, Contract::key,
                                      Device::Type::kCpu, 1, "flag-boundary",
                                      !first_flag);
      rejects<std::invalid_argument>(
          [&] {
            compat::LegacyRegistry::add_route(qualifications, Contract::operator_name,
                                            Contract::key, Device::Type::kCpu,
                                            0, "flag-boundary", first_flag);
          },
          "duplicate legacy device/slot route");
      qualifications.freeze();
      const auto unchanged = [&] {
        require(compat::LegacyRegistry::configuration_qualified<Contract>(
                    qualifications, Device::Type::kCpu, 0) == !first_flag &&
                    compat::LegacyRegistry::configuration_qualified<Contract>(
                        qualifications, Device::Type::kCpu, 1) == !first_flag &&
                    compat::LegacyRegistry::configuration_qualified<Contract>(
                        qualifications, Device::Type::kCpu, static_cast<std::size_t>(-1)) ==
                        !first_flag,
                "rejected registration changed shared holder qualification");
        require(compat::LegacyRegistry::indices(qualifications, Contract::operator_name,
                                              Device::Type::kCpu) ==
                    std::vector<std::size_t>({0, 1}),
                "rejected registration added a legacy slot");
      };
      unchanged();
      for (std::size_t slot : {std::size_t{0}, std::size_t{2}}) {
        rejects<std::logic_error>(
            [&] {
              compat::LegacyRegistry::add_route(
                  qualifications, Contract::operator_name, Contract::key, Device::Type::kCpu,
                  slot, "flag-boundary", first_flag);
            },
            "provider registration is frozen");
        unchanged();
      }
      trace({});
    }
    // Legacy-only contracts and inferred modern defaults can share a registry.
    {
      sdk::Registry mixed;
      mixed.add(provider("profiled", true));
      compat::LegacyRegistry::add_route(mixed, Contract::operator_name, Contract::key,
                                       Device::Type::kCpu, 0, "profiled");
      sdk::detail::FixedProviderAccess::attach<fixed_catalog>(mixed);
      compat::LegacyRegistry::attach_fixed_routes<fixed_routes_catalog>(mixed);
      const auto canonical = [](std::string id) -> sdk::Provider<CanonicalOnlyContract> {
        return {std::move(id), CanonicalOnlyContract::hash,
                [](const Context &, int, const CanonicalOnlyContract::Attrs &) {
                  return Support::Yes();
                },
                [](const Context &, int, const CanonicalOnlyContract::Attrs &) {
                  return std::make_unique<CanonicalOnlyKernel>();
                }};
      };
      mixed.add(canonical("modern-a"));
      mixed.add(canonical("modern-b"));
      rejects<std::invalid_argument>([&] { mixed.freeze(); },
                                     "ambiguous providers require an explicit default: test.canonical.only@1");
      require(!mixed.frozen(), "failed freeze published a registry");
      compat::LegacyRegistry::attach_fixed_routes<additional_routes_catalog>(mixed);
      mixed.set_default<CanonicalOnlyContract>("modern-a");
      mixed.freeze();
      require(compat::LegacyRegistry::indices(
                  mixed, Contract::operator_name, Device::Type::kCpu) ==
                  std::vector<std::size_t>{0, 7, 8},
              "freeze retry lost a catalog attached after failure");
      rejects<std::invalid_argument>([&] { mixed.prepare<Contract>(ctx, 3, {}); },
                                     "no explicit default provider");
      trace({"validate"});
      require(mixed.prepare<CanonicalOnlyContract>(ctx, 3, {}).provider_id() == "modern-a",
              "mixed profile lost its modern default after retry");
      trace({"validate"});
      require(bool(compat::LegacyRegistry::can_prepare<Contract>(mixed, ctx, 3, {}, 0)),
              "mixed profile lost its fixed legacy slot after retry");
      trace({"supports:yes", "validate"});

      sdk::Registry inferred;
      inferred.add(provider("fixed-route", true));
      compat::LegacyRegistry::add_route(inferred, Contract::operator_name, Contract::key,
                                       Device::Type::kCpu, 0, "fixed-route");
      inferred.set_default<Contract>(Device::Type::kCpu, "fixed-route");
      inferred.add(canonical("unique-modern"));
      inferred.freeze();
      require(inferred.prepare<CanonicalOnlyContract>(ctx, 3, {}).provider_id() == "unique-modern",
              "mixed profile suppressed a unique modern default");
      trace({"validate"});
      require(inferred.prepare<Contract>(ctx, 3, {}).provider_id() == "fixed-route",
              "mixed profile dropped an explicit device default");
      trace({"validate", "supports:yes", "construct"});
    }
    // Providers without a route never qualify for the legacy object protocol.
    {
      sdk::Provider<CanonicalOnlyContract> canonical;
      canonical.id = "canonical-only";
      canonical.contract_hash = CanonicalOnlyContract::hash;
      canonical.supports = [](const Context &, const int &,
                              const CanonicalOnlyContract::Attrs &) {
        return Support::Yes();
      };
      canonical.prepare = [](const Context &, const int &,
                             const CanonicalOnlyContract::Attrs &) {
        return std::make_unique<CanonicalOnlyKernel>();
      };
      sdk::Registry no_routes;
      no_routes.add(provider("ordinary", true));
      no_routes.add(std::move(canonical));
      no_routes.freeze();
      require(
          !compat::LegacyRegistry::configuration_qualified<Contract>(
              no_routes, Device::Type::kCpu, static_cast<std::size_t>(-1)) &&
              !compat::LegacyRegistry::configuration_qualified<CanonicalOnlyContract>(
                  no_routes, Device::Type::kCpu, static_cast<std::size_t>(-1)),
          "provider without a legacy route became qualified");
      trace({});
      auto modern = no_routes.prepare<CanonicalOnlyContract>(ctx, 3, {});
      modern.run(ctx, 3);
      trace({"validate", "validate"});
      auto ordinary = no_routes.prepare<Contract>(ctx, 3, {});
      trace({"validate", "supports:yes", "construct"});
      ordinary.run(ctx, 3);
      trace({"validate", "supports:yes"});
    }
    // Same textual ID in another Registry cannot inherit this Registry's flag.
    {
      sdk::Registry qualified, ordinary;
      qualified.add(provider("same-qualification-id", true));
      ordinary.add(provider("same-qualification-id", true));
      compat::LegacyRegistry::add_route(qualified, Contract::operator_name, Contract::key,
                                 Device::Type::kCpu, 0, "same-qualification-id",
                                 true);
      compat::LegacyRegistry::add_route(ordinary, Contract::operator_name, Contract::key,
                                Device::Type::kCpu, 0, "same-qualification-id",
                                false);
      qualified.freeze();
      ordinary.freeze();
      require(compat::LegacyRegistry::configuration_qualified<Contract>(
                  qualified, Device::Type::kCpu, 0) &&
                  !compat::LegacyRegistry::configuration_qualified<Contract>(
                      ordinary, Device::Type::kCpu, 0),
              "qualification leaked between independent Registry holders");
      trace({});
    }
    // A pure capability query may ask another Registry about the same
    // Contract. Updating the routing memo must not invalidate this outer
    // selection's remaining candidates or cause it to use the nested routes.
    {
      sdk::Registry nested;
      nested.add(provider("nested", true));
      compat::LegacyRegistry::add_route(nested, Contract::operator_name, Contract::key,
                              Device::Type::kCpu, 0, "nested");
      nested.freeze();
      sdk::Registry outer;
      auto first = provider("outer-first", false);
      first.supports = [&](const Context &context, const int &value,
                           const Contract::Attrs &attrs) {
        const auto queried =
            compat::LegacyRegistry::policy<Contract>(nested, context, value, attrs, 0);
        require(queried.provider_id == "nested", "nested query changed route");
        events.push_back("outer supports:no");
        return Support::No("outer rejected");
      };
      outer.add(std::move(first));
      outer.add(provider("outer-second", true));
      compat::LegacyRegistry::add_route(outer, Contract::operator_name, Contract::key,
                             Device::Type::kCpu, 0, "outer-first");
      compat::LegacyRegistry::add_route(outer, Contract::operator_name, Contract::key,
                             Device::Type::kCpu, 1, "outer-second");
      outer.freeze();
      for (int repeat = 0; repeat < 2; ++repeat) {
        auto chosen = compat::LegacyRegistry::prepare<Contract>(
            outer, ctx, 3, {}, static_cast<std::size_t>(-1));
        require(chosen.provider_id() == "outer-second",
                "nested routing memo escaped into automatic selection");
        trace({"supports:yes", "outer supports:no", "supports:yes", "validate",
               "construct"});
      }
    }
    {
      PlacementRegistry storage;
      auto register_route = [&](bool accepted) {
        auto &current = storage.create();
        auto dependency = std::make_shared<int>(42);
        auto descriptor = provider("same-id", accepted);
        descriptor.supports = [dependency, check = descriptor.supports](const auto &c, int x, const auto &v) {
          return check(c, x, v);
        };
        current.add(std::move(descriptor));
        compat::LegacyRegistry::add_route(current, Contract::operator_name, Contract::key,
                                          Device::Type::kCpu, 0, "same-id", true);
        current.freeze();
        return std::weak_ptr<int>(dependency);
      };
      auto observed = register_route(true);
      compat::LegacyRegistry::policy<Contract>(*storage.value, ctx, 1, {}, 0);
      trace({"supports:yes"});
      storage.reset();
      require(observed.expired(), "TLS routing memo retained provider resources");
      register_route(false);
      rejects<std::invalid_argument>(
          [&] { compat::LegacyRegistry::prepare<Contract>(*storage.value, ctx, 1, {}, 0); },
          "requested operator implementation does not support these parameters");
      trace({"supports:no"});
    }
    std::cout
        << "PASS immediate typed legacy preparation and exact failure order\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
