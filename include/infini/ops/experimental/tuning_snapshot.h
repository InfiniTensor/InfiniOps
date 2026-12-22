#pragma once

#include <infini/ops/provider_sdk.h>
#include <infini/ops/experimental/device_target.h>

#include <typeindex>
#include <type_traits>
#include <unordered_map>

namespace infini::ops::experimental::tuning {

enum class ExecutionMode { Unspecified, Eager, DeviceGraph, HostReplay };

struct Scope {
  // Supplied by the deployment from its verified artifact and environment
  // fingerprints and policies. An opaque stamp is never interpreted by Ops.
  std::string environment;
  ExecutionMode mode = ExecutionMode::Unspecified;
  std::size_t workspace_budget = 0;

  bool operator==(const Scope &other) const {
    return environment == other.environment && mode == other.mode &&
           workspace_budget == other.workspace_budget;
  }
};

// A host pins one snapshot before preparing a request or graph. A rule is
// admitted by the caller only after qualifying the entire binding domain
// accepted by the matching default plan, including later address rebindings.
// The snapshot neither benchmarks nor owns the execution resources.
class SelectionSnapshot final {
  struct Rules {
    virtual ~Rules() = default;
  };

  template <class Contract> struct TypedRules final : Rules {
    using Metadata = typename Contract::Metadata;
    using Attrs = typename Contract::Attrs;
    struct Entry {
      Device device;
      Metadata metadata;
      Attrs attrs;
      sdk::Registry::Preference<Contract> preference;
    };
    std::unordered_multimap<std::size_t, Entry> entries;

    const sdk::Registry::Preference<Contract> *find(Device device, const Metadata &metadata,
                       const Attrs &attrs) const {
      // A single rule has no competing bucket. Keep the full comparison
      // but avoid hashing every shape and stride just to find that rule.
      if (entries.size() == 1) {
        const auto &only = entries.begin()->second;
        return only.device == device && only.metadata == metadata && only.attrs == attrs
                   ? &only.preference : nullptr;
      }
      const auto range =
          entries.equal_range(sdk::CacheHash<Metadata>::get(metadata));
      for (auto it = range.first; it != range.second; ++it) {
        const auto &entry = it->second;
        if (entry.device == device && entry.metadata == metadata && entry.attrs == attrs)
          return &entry.preference;
      }
      return nullptr;
    }
  };

  using Tables = std::unordered_map<std::type_index, std::unique_ptr<Rules>>;

public:
  class Builder;

  template <class Contract>
  sdk::Plan<Contract> prepare(const sdk::Registry &registry, const Scope &scope,
                              const Context &ctx, const typename Contract::Args &args,
                              const typename Contract::Attrs &attrs,
                              const Policy &requested = {}) const {
    const auto *rules = table<Contract>(registry, scope, requested);
    if (!rules)
      return registry.prepare_fixed<Contract>(ctx, args, attrs, requested);
    return registry.prepare_preferred<Contract>(ctx, args, attrs, [&](const auto &metadata) {
      return rules->find(ctx.device, metadata, attrs);
    });
  }

  template <class Contract>
  Support can_prepare(const sdk::Registry &registry, const Scope &scope,
                      const Context &ctx, const typename Contract::Args &args,
                      const typename Contract::Attrs &attrs,
                      const Policy &requested = {}) const {
    // A table hit has already checked both the baseline and the replacement.
    if (qualified<Contract>(registry, scope, ctx, args, attrs, requested))
      return Support::Yes();
    return registry.can_prepare<Contract>(ctx, args, attrs, requested);
  }

private:
  friend class SnapshotPublication;
  friend class SelectionSession;
  SelectionSnapshot(std::shared_ptr<const int> registry, Scope scope, Tables tables)
      : registry_(std::move(registry)), scope_(std::move(scope)), tables_(std::move(tables)) {}

  template <class Contract>
  const TypedRules<Contract> *table(const sdk::Registry &registry, const Scope &scope,
                                    const Policy &requested) const {
    static_assert(std::is_same_v<Contract, std::remove_cv_t<Contract>>,
                  "tuning requires an unqualified contract type");
    if (!requested.provider_id.empty() || registry.cache_identity() != registry_ ||
        !(scope == scope_))
      return nullptr;
    const auto found = tables_.find(typeid(TypedRules<Contract>));
    return found == tables_.end() ? nullptr :
        static_cast<const TypedRules<Contract> *>(found->second.get());
  }

  template <class Contract>
  const Policy *qualified(const sdk::Registry &registry, const Scope &scope,
                          const Context &ctx, const typename Contract::Args &args,
                          const typename Contract::Attrs &attrs, const Policy &requested) const {
    const auto *rules = table<Contract>(registry, scope, requested);
    if (!rules || !Contract::validate(ctx, args, attrs, false))
      return nullptr;
    const auto *candidate = rules->find(ctx.device, Contract::metadata(args), attrs);
    // A recorded choice cannot widen the original support domain. Recheck both
    // sides before preparing any implementation or submitting any work.
    if (candidate && registry.replaceable<Contract>(ctx) && registry.can_prepare<Contract>(ctx, args, attrs, requested) &&
        registry.can_prepare<Contract>(ctx, args, attrs, candidate->policy()))
      return &candidate->policy();
    return nullptr;
  }

  const std::shared_ptr<const int> registry_;
  const Scope scope_;
  const Tables tables_;
};

class SelectionSnapshot::Builder final {
public:
  Builder(const sdk::Registry &registry, Scope scope)
      : registry_(registry.cache_identity()), scope_(std::move(scope)) {
    if (!registry.frozen() || !registry_ || scope_.environment.empty() ||
        scope_.mode == ExecutionMode::Unspecified)
      throw std::invalid_argument("tuning requires a frozen registry and explicit scope");
  }

  template <class Contract>
  void add_qualified(Device device, typename Contract::Metadata metadata,
                     typename Contract::Attrs attrs, Policy policy) {
    insert<Contract>(device, std::move(metadata), std::move(attrs),
                     sdk::Registry::Preference<Contract>(device, std::move(policy)));
  }

private:
  template <class Contract>
  void insert(Device device, typename Contract::Metadata metadata,
              typename Contract::Attrs attrs, sdk::Registry::Preference<Contract> preference) {
    static_assert(std::is_same_v<Contract, std::remove_cv_t<Contract>>,
                  "tuning requires an unqualified contract type");
    if (!registry_ || preference.policy().provider_id.empty() || !(attrs == attrs))
      throw std::invalid_argument("invalid qualified tuning decision");
    const std::type_index key(typeid(TypedRules<Contract>));
    auto found = tables_.find(key);
    if (found == tables_.end())
      found = tables_.emplace(key, std::make_unique<TypedRules<Contract>>()).first;
    auto &table = static_cast<TypedRules<Contract> &>(*found->second);
    if (table.find(device, metadata, attrs))
      throw std::invalid_argument("duplicate tuning decision");
    const auto hash = sdk::CacheHash<typename Contract::Metadata>::get(metadata);
    table.entries.emplace(hash, typename TypedRules<Contract>::Entry{
        device, std::move(metadata), std::move(attrs), std::move(preference)});
  }

public:
  // Cold path only. Insert one exact workload into the existing snapshot.
  // A failed admission adds no decision. The caller decides whether an
  // unqualified workload may use its original product default.
  template <class Contract>
  Support add_for_target(const sdk::Registry &registry, const std::string &deployment,
                         const DeviceTarget &target, const Context &ctx,
                         const typename Contract::Args &args,
                         const typename Contract::Attrs &attrs,
                         const std::vector<QualifiedImage> &ordered) {
    if (!registry_ || registry.cache_identity() != registry_ ||
        ctx.device != target.device || scope_.environment != target.environment(deployment))
      return Support::No("target differs from snapshot scope");
    if (!registry.replaceable<Contract>(ctx))
      return Support::No("default provider cannot be replaced");
    auto baseline = registry.can_prepare<Contract>(ctx, args, attrs);
    if (!baseline)
      return baseline;
    for (const auto &image : ordered) {
      if (!image.matches(target) || image.workspace_bytes > scope_.workspace_budget ||
          (scope_.mode == ExecutionMode::DeviceGraph && !image.graph_qualified))
        continue;
      Policy policy{image.provider_id};
      if (!registry.can_prepare<Contract>(ctx, args, attrs, policy))
        continue;
      insert<Contract>(ctx.device, Contract::metadata(args), attrs,
                       registry.resolve_preference<Contract>(ctx, std::move(policy)));
      return Support::Yes();
    }
    return Support::No("no qualified provider image for target and workload");
  }

  std::shared_ptr<const SelectionSnapshot> finish() && {
    if (!registry_)
      throw std::logic_error("tuning snapshot is already frozen");
    return std::shared_ptr<const SelectionSnapshot>(
        new SelectionSnapshot(std::move(registry_), std::move(scope_), std::move(tables_)));
  }

private:
  std::shared_ptr<const int> registry_;
  Scope scope_;
  Tables tables_;
};

} // namespace infini::ops::experimental::tuning
