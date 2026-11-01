#pragma once
#include <infini/ops/runtime.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <utility>

namespace infini::ops::sdk {
// Preserve public invalid_argument classification while distinguishing factory
// rejection from exceptions thrown by a provider's capability query.
class LegacySelectionError : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

template <class Contract> class Kernel {
public:
  virtual ~Kernel() = default;
  virtual std::size_t workspace_size_in_bytes() const { return 0; }
  virtual bool capture_safe() const { return false; }
  virtual void execute(const Context &, const typename Contract::Args &,
                       const typename Contract::Attrs &) = 0;
};

// An explicitly qualified provider may expose an additional typed object
// protocol on its already prepared kernel. It owns no registry or selection.
// Ordinary providers and strict typed Plan::run do not opt into this channel.
namespace detail {
struct EmptyInvocationState {};
struct EmptyConfigurationUpdate {};
template <class Family, class = void> struct BindingConfigurationUpdate {
  using Type = EmptyConfigurationUpdate;
};
template <class Family>
struct BindingConfigurationUpdate<
    Family, std::void_t<typename Family::ConfigurationUpdate>> {
  using Type = typename Family::ConfigurationUpdate;
};
template <class Family, class = void> struct BindingInvocationState {
  using Type = EmptyInvocationState;
};
template <class Family>
struct BindingInvocationState<Family,
                              std::void_t<typename Family::InvocationState>> {
  using Type = typename Family::InvocationState;
};
template <class State, class = void> struct BindingWorkspaceValidation {
  static bool required(const State &) { return true; }
};
template <class State>
struct BindingWorkspaceValidation<
    State, std::void_t<decltype(std::declval<const State &>()
                                    .require_workspace_validation())>> {
  static bool required(const State &state) {
    return state.require_workspace_validation();
  }
};
} // namespace detail
template <class Family>
using BindingInvocationState =
    typename detail::BindingInvocationState<Family>::Type;
template <class Family>
using BindingConfigurationUpdate =
    typename detail::BindingConfigurationUpdate<Family>::Type;

template <class Family> class PreparedExecutionBinding {
public:
  virtual ~PreparedExecutionBinding() = default;
  virtual void execute_binding(const Context &,
                               const typename Family::Args &) = 0;
  virtual void
  execute_binding_with_state(const Context &context,
                             const typename Family::Args &args,
                             const BindingInvocationState<Family> &) {
    execute_binding(context, args);
  }
  virtual void reset_owner() noexcept {}
  virtual void update_configuration(BindingConfigurationUpdate<Family>) {
    throw std::invalid_argument(
        "prepared binding has no configuration update protocol");
  }
};

template <class Contract> struct Provider {
  std::string id;
  std::string contract_hash;
  std::function<Support(const Context &, const typename Contract::Args &,
                        const typename Contract::Attrs &)>
      supports;
  std::function<std::unique_ptr<Kernel<Contract>>(
      const Context &, const typename Contract::Args &,
      const typename Contract::Attrs &)>
      prepare;
};

struct ProviderBase {
  virtual ~ProviderBase() = default;
  virtual std::type_index contract_type() const = 0;
  virtual std::string contract_key() const = 0;
  virtual std::string contract_hash() const = 0;
};

template <class Contract> struct ProviderHolder final : ProviderBase {
  explicit ProviderHolder(Provider<Contract> value) : value(std::move(value)) {}
  std::type_index contract_type() const override { return typeid(Contract); }
  std::string contract_key() const override { return Contract::key; }
  std::string contract_hash() const override { return Contract::hash; }
  Provider<Contract> value;
};

// A contract may compare live argument metadata without allocating a second
// snapshot. Preparation/cache keys still own their complete metadata values.
template <class Contract, class = void> struct MetadataMatches {
  static bool get(const typename Contract::Args &args,
                  const typename Contract::Metadata &metadata) {
    return Contract::metadata(args) == metadata;
  }
};
template <class Contract>
struct MetadataMatches<
    Contract, std::void_t<decltype(Contract::matches_metadata(
                  std::declval<const typename Contract::Args &>(),
                  std::declval<const typename Contract::Metadata &>()))>> {
  static bool get(const typename Contract::Args &args,
                  const typename Contract::Metadata &metadata) {
    return Contract::matches_metadata(args, metadata);
  }
};

template <class Contract> class Plan;

namespace detail {
// Only contracts declaring an execution family can expose its qualified
// prepared-object protocol. The slot is private to Plan; callers never receive
// a raw binding token. Ordinary typed kernels keep their resource query rules.
template <class Contract, class = void> class PreparedBindingSlot {
  friend class Plan<Contract>;
  explicit PreparedBindingSlot(Kernel<Contract> *) {}
  template <class Family> PreparedExecutionBinding<Family> *get() const {
    return nullptr;
  }
  void reset() noexcept {}
  std::size_t workspace_size_in_bytes() const { return 0; }
};

template <class Contract>
class PreparedBindingSlot<Contract,
                          std::void_t<typename Contract::ExecutionFamily>> {
  friend class Plan<Contract>;
  using Family = typename Contract::ExecutionFamily;
  explicit PreparedBindingSlot(Kernel<Contract> *kernel)
      : binding_(dynamic_cast<PreparedExecutionBinding<Family> *>(kernel)),
        workspace_bytes_(binding_ ? kernel->workspace_size_in_bytes() : 0) {}
  PreparedBindingSlot(PreparedBindingSlot &&other) noexcept
      : binding_(std::exchange(other.binding_, nullptr)),
        workspace_bytes_(std::exchange(other.workspace_bytes_, 0)) {}
  PreparedBindingSlot &operator=(PreparedBindingSlot &&other) noexcept {
    if (this != &other) {
      binding_ = std::exchange(other.binding_, nullptr);
      workspace_bytes_ = std::exchange(other.workspace_bytes_, 0);
    }
    return *this;
  }
  template <class RequestedFamily>
  PreparedExecutionBinding<RequestedFamily> *get() const {
    if constexpr (std::is_same_v<RequestedFamily, Family>)
      return binding_;
    else
      return nullptr;
  }
  std::size_t workspace_size_in_bytes() const { return workspace_bytes_; }
  void reset() noexcept {
    binding_ = nullptr;
    workspace_bytes_ = 0;
  }
  PreparedExecutionBinding<Family> *binding_;
  // This is the qualified binding's fixed preparation budget only. The strict
  // Plan::run path continues querying the kernel on each invocation.
  std::size_t workspace_bytes_;
};
} // namespace detail

template <class Contract> class Plan {
  inline static constexpr bool kNothrowMoveAssignment =
      std::is_nothrow_move_assignable_v<typename Contract::Metadata> &&
      std::is_nothrow_move_assignable_v<typename Contract::Attrs> &&
      std::is_nothrow_move_assignable_v<Device>;

public:
  Plan(Plan &&) = default;
  Plan &operator=(Plan &&other) noexcept(kNothrowMoveAssignment) {
    if (this == &other)
      return *this;
    const auto assign = [&] {
      provider_ = std::move(other.provider_);
      binding_ = std::move(other.binding_);
      kernel_ = std::move(other.kernel_);
      metadata_ = std::move(other.metadata_);
      attrs_ = std::move(other.attrs_);
      prepared_device_ = std::move(other.prepared_device_);
      configuration_updated_ = other.configuration_updated_;
    };
    if constexpr (kNothrowMoveAssignment)
      assign();
    else {
      try {
        assign();
      } catch (...) {
        // A failed metadata/attribute move must not leave an executable new
        // native object paired with the destination's old device or state.
        binding_.reset();
        throw;
      }
    }
    return *this;
  }
  Plan(const Plan &) = delete;
  Plan &operator=(const Plan &) = delete;
  const std::string &provider_id() const { return provider_->value.id; }
  Device prepared_device() const { return prepared_device_; }
  std::size_t workspace_size_in_bytes() const {
    return kernel_->workspace_size_in_bytes();
  }
  bool capture_safe() const { return kernel_->capture_safe(); }
  template <class Family> bool has_binding() const {
    return binding_.template get<Family>() != nullptr;
  }
  template <class Family> std::size_t binding_workspace_size_in_bytes() const {
    return has_binding<Family>() ? binding_.workspace_size_in_bytes() : 0;
  }
  template <class Family> void reset_binding_owner() noexcept {
    if (auto *binding = binding_.template get<Family>())
      binding->reset_owner();
  }
  template <class Family>
  void update_binding_configuration(BindingConfigurationUpdate<Family> update) {
    auto *binding = binding_.template get<Family>();
    if (!binding)
      throw std::invalid_argument(
          "prepared provider has no qualified execution binding");
    binding->update_configuration(std::move(update));
    configuration_updated_ = true;
  }
  template <class Family>
  void run_binding(const Context &context, const typename Family::Args &args,
                   const BindingInvocationState<Family> &state = {}) {
    auto *binding = binding_.template get<Family>();
    if (!binding)
      throw std::invalid_argument(
          "prepared provider has no qualified execution binding");
    if (context.device != prepared_device_)
      throw std::invalid_argument(
          "execution binding differs from prepared device");
    const auto required = binding_.workspace_size_in_bytes();
    if (detail::BindingWorkspaceValidation<
            BindingInvocationState<Family>>::required(state) &&
        required &&
        (!context.workspace || context.workspace_size_in_bytes < required))
      throw std::invalid_argument("missing or undersized plan workspace");
    // The binding owns its versioned execution validation. In particular, an
    // old object's invocation overload need not be a supported constructor.
    // Never catch an execution failure to reprepare or change the provider.
    binding->execute_binding_with_state(context, args, state);
  }
  // Plans are non-reentrant. Bindings can change addresses, not metadata.
  // Direct execution never acquires transient workspace (graph owner supplies
  // it).
  void run(const Context &context, const typename Contract::Args &args) {
    if (configuration_updated_)
      throw std::invalid_argument(
          "legacy configuration update invalidated strict execution");
    auto valid = Contract::validate(context, args, attrs_, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!MetadataMatches<Contract>::get(args, metadata_))
      throw std::invalid_argument("prepared tensor metadata changed");
    auto support = provider_->value.supports(context, args, attrs_);
    if (!support)
      throw std::invalid_argument(support.reason);
    const auto required = workspace_size_in_bytes();
    if (required &&
        (!context.workspace || context.workspace_size_in_bytes < required))
      throw std::invalid_argument("missing or undersized plan workspace");
    // Intentionally no catch/retry: execution may already have side effects.
    kernel_->execute(context, args, attrs_);
  }
  void run(const Context &context, const typename Contract::Args &args,
           const typename Contract::Attrs &attrs) {
    if (!(attrs == attrs_))
      throw std::invalid_argument("prepared attributes changed");
    run(context, args);
  }
  // Convenience submission; the lease lives through submission. Its owner
  // must defer reuse for asynchronous devices, as in InfiniRT/LM's protocol.
  void call(const Context &context, const typename Contract::Args &args) {
    const auto bytes = workspace_size_in_bytes();
    if (!bytes || context.workspace || context.workspace_size_in_bytes) {
      run(context, args);
      return;
    }
    if (!context.acquire_workspace)
      throw std::invalid_argument("no workspace allocator in context");
    auto lease = context.acquire_workspace(bytes);
    if (!lease.data || lease.size_in_bytes < bytes)
      throw std::invalid_argument("workspace allocator returned short lease");
    auto invocation = context;
    invocation.workspace = lease.data.get();
    invocation.workspace_size_in_bytes = lease.size_in_bytes;
    run(invocation, args);
  }

private:
  friend class Registry;
  Plan(std::shared_ptr<const ProviderHolder<Contract>> provider,
       std::unique_ptr<Kernel<Contract>> kernel, const Context &context,
       const typename Contract::Args &args,
       const typename Contract::Attrs &attrs)
      : provider_(std::move(provider)), binding_(kernel.get()),
        kernel_(std::move(kernel)), metadata_(Contract::metadata(args)),
        attrs_(attrs), prepared_device_(context.device) {}
  std::shared_ptr<const ProviderHolder<Contract>> provider_;
  // Transfer and clear the binding before transferring kernel ownership. If a
  // later metadata move throws, the moved-from Plan cannot retain a dangling
  // binding to the destroyed destination kernel.
  detail::PreparedBindingSlot<Contract> binding_;
  std::unique_ptr<Kernel<Contract>> kernel_;
  typename Contract::Metadata metadata_;
  typename Contract::Attrs attrs_;
  bool configuration_updated_ = false;
  Device prepared_device_;
};

class Registry {
public:
  const std::shared_ptr<const int> &cache_identity() const {
    return cache_identity_;
  }
  std::size_t cache_generation() const {
    return cache_generation_.load(std::memory_order_relaxed);
  }
  void clear_plan_cache() const {
    cache_generation_.fetch_add(1, std::memory_order_relaxed);
  }
  // Legacy slot identities are metadata on this registry, not a second
  // dispatcher. Every route ends at an ordinary typed Provider/Plan.
  void add_legacy_route(const std::string &op, const std::string &contract,
                        Device::Type device, std::size_t slot,
                        const std::string &provider,
                        bool pinned_configuration_protocol = false) {
    require_mutable();
    const auto found = providers_.find(provider);
    if (found == providers_.end() || found->second->contract_key() != contract)
      throw std::invalid_argument(
          "legacy route has no matching typed provider");
    auto &routes = legacy_routes_[contract];
    if (!routes.emplace(std::make_pair(device, slot), provider).second)
      throw std::invalid_argument("duplicate legacy device/slot route");
    legacy_slots_[op][device].push_back(slot);
    legacy_configuration_qualification_[provider] =
        pinned_configuration_protocol;
  }
  template <class Contract>
  bool legacy_has_route(Device::Type device, std::size_t slot) const {
    require_frozen();
    const auto found = legacy_routes_.find(Contract::key);
    if (found == legacy_routes_.end())
      return false;
    for (const auto &route : found->second)
      if (route.first.first == device &&
          (slot == static_cast<std::size_t>(-1) || route.first.second == slot))
        return true;
    return false;
  }
  template <class Contract>
  bool legacy_configuration_qualified(Device::Type device,
                                      std::size_t slot) const {
    require_frozen();
    const auto found = legacy_routes_.find(Contract::key);
    if (found == legacy_routes_.end())
      return false;
    bool any = false;
    for (const auto &route : found->second) {
      if (route.first.first != device ||
          (slot != static_cast<std::size_t>(-1) && route.first.second != slot))
        continue;
      any = true;
      const auto qualification =
          legacy_configuration_qualification_.find(route.second);
      if (qualification == legacy_configuration_qualification_.end() ||
          !qualification->second)
        return false;
    }
    return any;
  }
  std::vector<std::size_t> legacy_indices(const std::string &op,
                                          Device::Type device) const {
    require_frozen();
    const auto found = legacy_slots_.find(op);
    if (found == legacy_slots_.end())
      return {};
    const auto dev = found->second.find(device);
    if (dev == found->second.end())
      return {};
    auto result = dev->second;
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
  }
  template <class Contract>
  Policy
  legacy_policy(const Context &context, const typename Contract::Args &args,
                const typename Contract::Attrs &attrs, std::size_t slot) const {
    require_frozen();
    const auto automatic = slot == static_cast<std::size_t>(-1);
    if (!automatic) {
      const auto op = legacy_slots_.find(Contract::operator_name);
      const auto active = [&] {
        if (op == legacy_slots_.end())
          return false;
        const auto device = op->second.find(context.device.type());
        return device != op->second.end() &&
               std::find(device->second.begin(), device->second.end(), slot) !=
                   device->second.end();
      }();
      if (!active)
        throw LegacySelectionError(
            "requested operator implementation is not active");
    }
    const auto found = legacy_routes_.find(Contract::key);
    if (found == legacy_routes_.end())
      throw LegacySelectionError(
          automatic
              ? "no active operator implementation supports these parameters"
              : "operator implementation has no matching interface");
    for (const auto &route : found->second) {
      if (route.first.first != context.device.type())
        continue;
      if (slot != static_cast<std::size_t>(-1) && route.first.second != slot)
        continue;
      auto provider = lookup<Contract>(route.second);
      const auto support = provider->value.supports(context, args, attrs);
      if (support)
        return Policy{route.second};
      if (slot != static_cast<std::size_t>(-1))
        throw LegacySelectionError("requested operator implementation does "
                                   "not support these parameters");
    }
    throw LegacySelectionError(
        automatic
            ? "no active operator implementation supports these parameters"
            : "operator implementation has no matching interface");
  }
  template <class Contract> void add(Provider<Contract> provider) {
    require_mutable();
    if (provider.id.empty() || !provider.supports || !provider.prepare)
      throw std::invalid_argument("incomplete provider descriptor");
    if (provider.contract_hash != Contract::hash)
      throw std::invalid_argument("provider contract fingerprint mismatch");
    if (providers_.count(provider.id))
      throw std::invalid_argument("duplicate provider ID: " + provider.id);
    for (const auto &entry : providers_) {
      if (entry.second->contract_key() == Contract::key &&
          (entry.second->contract_type() != std::type_index(typeid(Contract)) ||
           entry.second->contract_hash() != Contract::hash))
        throw std::invalid_argument("conflicting public contract identity");
    }
    const auto id = provider.id;
    providers_.emplace(
        id, std::make_shared<ProviderHolder<Contract>>(std::move(provider)));
  }
  template <class Contract> void set_default(std::string provider_id) {
    set_default(Contract::key, std::move(provider_id));
  }
  void set_default(const std::string &contract_key, std::string provider_id) {
    require_mutable();
    const auto found = providers_.find(provider_id);
    if (found == providers_.end() ||
        found->second->contract_key() != contract_key)
      throw std::invalid_argument(
          "default provider does not implement contract");
    if (defaults_.count(contract_key))
      throw std::invalid_argument("duplicate default policy for contract");
    defaults_[contract_key] = std::move(provider_id);
  }
  void freeze() {
    require_mutable();
    std::map<std::string, std::vector<std::string>> candidates;
    for (const auto &entry : providers_)
      candidates[entry.second->contract_key()].push_back(entry.first);
    auto resolved = defaults_;
    for (const auto &entry : candidates) {
      if (legacy_routes_.count(entry.first))
        continue;
      if (resolved.count(entry.first))
        continue;
      if (entry.second.size() != 1)
        throw std::invalid_argument(
            "ambiguous providers require an explicit default: " + entry.first);
      resolved.emplace(entry.first, entry.second.front());
    }
    defaults_ = std::move(resolved);
    frozen_ = true;
  }
  bool frozen() const { return frozen_; }
  std::size_t registered_provider_count() const {
    require_frozen();
    return providers_.size();
  }
  template <class Contract> std::vector<std::string> provider_ids() const {
    require_frozen();
    std::vector<std::string> result;
    for (const auto &entry : providers_)
      if (entry.second->contract_type() == std::type_index(typeid(Contract)))
        result.push_back(entry.first);
    return result;
  }
  template <class Contract>
  Support can_prepare(const Context &ctx, const typename Contract::Args &args,
                      const typename Contract::Attrs &attrs,
                      const Policy &policy = {}) const {
    require_frozen();
    auto valid = Contract::validate(ctx, args, attrs, false);
    if (!valid)
      return valid;
    std::shared_ptr<const ProviderHolder<Contract>> provider;
    try {
      provider = select<Contract>(policy);
    } catch (const std::invalid_argument &error) {
      return Support::No(error.what());
    }
    return provider->value.supports(ctx, args, attrs);
  }
  template <class Contract>
  Plan<Contract> prepare(const Context &ctx,
                         const typename Contract::Args &args,
                         const typename Contract::Attrs &attrs,
                         const Policy &policy = {}) const {
    require_frozen();
    auto valid = Contract::validate(ctx, args, attrs, false);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    auto provider = select<Contract>(policy);
    auto supported = provider->value.supports(ctx, args, attrs);
    if (!supported)
      throw std::invalid_argument(supported.reason);
    auto kernel = provider->value.prepare(ctx, args, attrs);
    if (!kernel)
      throw std::runtime_error("provider returned a null plan");
    return Plan<Contract>(std::move(provider), std::move(kernel), ctx, args,
                          attrs);
  }

private:
  void require_mutable() const {
    if (frozen_)
      throw std::logic_error("provider registration is frozen");
  }
  void require_frozen() const {
    if (!frozen_)
      throw std::logic_error("registry must be frozen before use");
  }
  template <class Contract>
  std::shared_ptr<const ProviderHolder<Contract>>
  lookup(const std::string &id) const {
    auto it = providers_.find(id);
    if (it == providers_.end())
      throw std::invalid_argument("unknown provider: " + id);
    auto typed =
        std::dynamic_pointer_cast<const ProviderHolder<Contract>>(it->second);
    if (!typed)
      throw std::invalid_argument("provider belongs to another contract");
    return typed;
  }
  template <class Contract>
  std::shared_ptr<const ProviderHolder<Contract>>
  select(const Policy &policy) const {
    if (!policy.provider_id.empty())
      return lookup<Contract>(policy.provider_id);
    auto it = defaults_.find(Contract::key);
    if (it == defaults_.end())
      throw std::invalid_argument("no explicit default provider");
    return lookup<Contract>(it->second);
  }
  bool frozen_ = false;
  std::map<std::string, std::shared_ptr<const ProviderBase>> providers_;
  std::map<std::string, std::string> defaults_;
  using LegacyRoutes =
      std::map<std::pair<Device::Type, std::size_t>, std::string>;
  std::map<std::string, LegacyRoutes> legacy_routes_;
  std::map<std::string, bool> legacy_configuration_qualification_;
  std::map<std::string, std::map<Device::Type, std::vector<std::size_t>>>
      legacy_slots_;
  std::shared_ptr<const int> cache_identity_ = std::make_shared<const int>(0);
  mutable std::atomic<std::size_t> cache_generation_{0};
};

inline void cache_hash_combine(std::size_t &seed, std::size_t value) {
  seed ^= value + std::size_t{0x9e3779b9} + (seed << 6) + (seed >> 2);
}
template <class T, class = void> struct CacheHash {
  static std::size_t get(const T &value) { return std::hash<T>{}(value); }
};
template <class T>
struct CacheHash<T, std::void_t<decltype(std::declval<T>().cache_hash())>> {
  static std::size_t get(const T &value) { return value.cache_hash(); }
};
template <class T> struct CacheHash<std::optional<T>> {
  static std::size_t get(const std::optional<T> &value) {
    std::size_t seed = value.has_value();
    if (value)
      cache_hash_combine(seed, CacheHash<T>::get(*value));
    return seed;
  }
};
template <class T> struct CacheHash<std::vector<T>> {
  static std::size_t get(const std::vector<T> &values) {
    std::size_t seed = values.size();
    for (const auto &value : values)
      cache_hash_combine(seed, CacheHash<T>::get(value));
    return seed;
  }
};
template <class T, std::size_t N> struct CacheHash<std::array<T, N>> {
  static std::size_t get(const std::array<T, N> &values) {
    std::size_t seed = N;
    for (const auto &value : values)
      cache_hash_combine(seed, CacheHash<T>::get(value));
    return seed;
  }
};
template <class... T> struct CacheHash<std::tuple<T...>> {
  static std::size_t get(const std::tuple<T...> &values) {
    std::size_t seed = sizeof...(T);
    std::apply(
        [&](const auto &...value) {
          (cache_hash_combine(seed, CacheHash<T>::get(value)), ...);
        },
        values);
    return seed;
  }
};
template <> struct CacheHash<TensorMetadata> {
  static std::size_t get(const TensorMetadata &value) {
    std::size_t seed = CacheHash<decltype(value.shape)>::get(value.shape);
    cache_hash_combine(seed,
                       CacheHash<decltype(value.strides)>::get(value.strides));
    cache_hash_combine(seed, static_cast<std::size_t>(value.dtype));
    cache_hash_combine(seed, static_cast<std::size_t>(value.device.type()));
    cache_hash_combine(seed, static_cast<std::size_t>(value.device.index()));
    return seed;
  }
};
template <class Metadata, class Key> struct PlanCacheHasher {
  std::size_t operator()(const Metadata &metadata, const Key &key) const {
    auto seed = CacheHash<Metadata>::get(metadata);
    cache_hash_combine(seed, CacheHash<Key>::get(key));
    return seed;
  }
};

// Compatibility contracts can share a public operator's invalidation counter.
// Ordinary contracts need no extra state or invalidation interface.
template <class Contract, class = void> struct ContractCacheEpoch {
  static constexpr std::size_t get() { return 0; }
};
template <class Contract>
struct ContractCacheEpoch<Contract,
                          std::void_t<decltype(Contract::cache_epoch())>> {
  static std::size_t get() { return Contract::cache_epoch(); }
};

// Compatibility keeps every prepared shape/configuration until explicit
// invalidation, as the old Call protocol did. Hashes only locate a bucket;
// complete key equality decides reuse. Addresses are absent from metadata.
struct StrictPlanSubmit {
  template <class Contract>
  void operator()(Plan<Contract> &plan, const Context &context,
                  const typename Contract::Args &args) const {
    plan.call(context, args);
  }
};
template <class Submit, class PreparedPlan, class = void>
struct PreserveCachedPlanOnFailure {
  static bool get(const Submit &, const PreparedPlan &) { return false; }
};
template <class Submit, class PreparedPlan>
struct PreserveCachedPlanOnFailure<
    Submit, PreparedPlan,
    std::void_t<decltype(std::declval<const Submit &>().preserve_on_failure(
        std::declval<const PreparedPlan &>()))>> {
  static bool get(const Submit &submit, const PreparedPlan &plan) {
    return submit.preserve_on_failure(plan);
  }
};
template <class Contract, class Key, class Prepare,
          class Hasher = PlanCacheHasher<typename Contract::Metadata, Key>,
          class Submit = StrictPlanSubmit>
void cached_call(const Registry &registry, const Context &ctx,
                 const typename Contract::Args &args, const Key &key,
                 Prepare &&prepare, Hasher hasher = {}, Submit submit = {}) {
  struct Generation {
    std::size_t registry;
    std::size_t contract;
    bool operator==(const Generation &other) const {
      return registry == other.registry && contract == other.contract;
    }
    bool operator!=(const Generation &other) const { return !(*this == other); }
  };
  struct Entry {
    std::shared_ptr<const int> registry_identity;
    Generation generation{0, 0};
    typename Contract::Metadata metadata;
    Key key;
    std::unique_ptr<Plan<Contract>> plan;
    bool active = false;
  };
  struct Store {
    std::unordered_multimap<std::size_t, std::unique_ptr<Entry>> entries;
    std::map<const int *, Generation> observed_generations;
    bool deferred_cleanup = false;
  };
  static thread_local Store store;
  const auto metadata = Contract::metadata(args);
  const Generation generation{registry.cache_generation(),
                              ContractCacheEpoch<Contract>::get()};
  // Borrow only during this synchronous lookup. A newly retained Entry below
  // still copies the shared owner, so Registry destruction/address reuse
  // cannot alias a surviving cache entry.
  const auto &identity = registry.cache_identity();
  auto observed = store.observed_generations.find(identity.get());
  if (store.deferred_cleanup || observed == store.observed_generations.end() ||
      observed->second != generation) {
    store.observed_generations[identity.get()] = generation;
    store.deferred_cleanup = false;
    for (auto it = store.entries.begin(); it != store.entries.end();) {
      const auto &entry = *it->second;
      if (entry.generation !=
          store.observed_generations.at(entry.registry_identity.get())) {
        if (entry.active) {
          store.deferred_cleanup = true;
          ++it;
        } else
          it = store.entries.erase(it);
      } else
        ++it;
    }
  }
  const auto hash = hasher(metadata, key);
  Entry *entry = nullptr;
  const auto bucket = store.entries.equal_range(hash);
  for (auto it = bucket.first; it != bucket.second; ++it) {
    auto &candidate = *it->second;
    if (candidate.registry_identity == identity &&
        candidate.generation == generation && candidate.metadata == metadata &&
        candidate.key == key) {
      entry = &candidate;
      break;
    }
  }
  if (entry && entry->active) {
    auto nested = prepare();
    submit(nested, ctx, args);
    return;
  }
  if (!entry) {
    auto created = std::make_unique<Entry>(
        Entry{identity, generation, metadata, key,
              std::make_unique<Plan<Contract>>(prepare()), false});
    entry = created.get();
    store.entries.emplace(hash, std::move(created));
  } else if (!entry->plan) {
    entry->plan = std::make_unique<Plan<Contract>>(prepare());
  }
  entry->active = true;
  try {
    submit(*entry->plan, ctx, args);
    entry->active = false;
  } catch (...) {
    entry->active = false;
    if (!PreserveCachedPlanOnFailure<Submit, Plan<Contract>>::get(submit,
                                                                  *entry->plan))
      entry->plan.reset();
    throw;
  }
}

// The assembly owns one immutable registry. Providers never own another
// runtime.
INFINIOPS_API const Registry &global_registry();
} // namespace infini::ops::sdk

// One source file is a complete source-provider extension. The assembly tool
// creates explicit references, so registration does not depend on constructors
// or a linker retaining unreferenced objects from a static archive.
#define INFINIOPS_REGISTER_PROVIDER(name, factory)                             \
  namespace infini::ops::sdk {                                                 \
  void register_##name(Registry &registry) { registry.add(factory()); }        \
  }
