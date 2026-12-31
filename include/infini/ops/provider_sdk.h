#pragma once
#include <infini/ops/detail/fixed_provider_catalog.h>
#include <infini/ops/runtime.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <utility>

#define INFINIOPS_HAS_CAN_PREPARE_WITH_ID 1

namespace infini::ops::experimental::tuning {
template <class> class PreparedChoice;
}

namespace infini::ops::sdk {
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

namespace detail {
struct UnavailableKernelBinding {};
template <class Contract, class = void> struct KernelBindingType {
  using Type = UnavailableKernelBinding;
  static constexpr bool available = false;
};
template <class Contract>
struct KernelBindingType<Contract,
                         std::void_t<typename Contract::ExecutionFamily>> {
  using Type = PreparedExecutionBinding<typename Contract::ExecutionFamily>;
  static constexpr bool available = true;
};
} // namespace detail

template <class Contract> class Kernel {
public:
  using ExecutionBinding = typename detail::KernelBindingType<Contract>::Type;
  virtual ~Kernel() = default;
  virtual std::size_t workspace_size_in_bytes() const { return 0; }
  virtual bool capture_safe() const { return false; }
  // A binding is a view of this kernel, never an independently owned object.
  // The default preserves the existing opt-in via multiple inheritance.
  // SDK adapters with a statically known facet can return its exact subobject
  // without re-traversing RTTI. It must remain valid for this kernel's life.
  virtual ExecutionBinding *prepared_execution_binding() noexcept {
    if constexpr (detail::KernelBindingType<Contract>::available)
      return dynamic_cast<ExecutionBinding *>(this);
    else
      return nullptr;
  }
  // Check restrictions that depend on the prepared instance, before any
  // submission. No allocation, selection, mutation or device work here.
  virtual Support binding_support(const Context &) const { return Support::Yes(); }
  virtual void execute(const Context &, const typename Contract::Args &,
                       const typename Contract::Attrs &) = 0;
};

// One local class per translation unit. The registration site knows the
// concrete class, so it need not appear in its own base list.
template <class C>
struct Implementation : Kernel<C> {
  using Contract = C;
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support supports(const Context &, const Args &, const Attrs &) {
    return Support::Yes();
  }
};

namespace detail {
// All consumers of a prepared execution binding use the same live checks.
// Neither path may catch an execution failure to reprepare or change provider.
template <class Family>
void run_prepared_binding(PreparedExecutionBinding<Family> *binding,
                          Device prepared_device, std::size_t required,
                          const Context &context,
                          const typename Family::Args &args,
                          const sdk::BindingInvocationState<Family> &state) {
  if (!binding)
    throw std::invalid_argument(
        "prepared provider has no qualified execution binding");
  if (context.device != prepared_device)
    throw std::invalid_argument(
        "execution binding differs from prepared device");
  if (BindingWorkspaceValidation<sdk::BindingInvocationState<Family>>::required(
          state) &&
      required &&
      (!context.workspace || context.workspace_size_in_bytes < required))
    throw std::invalid_argument("missing or undersized plan workspace");
  // The binding owns its versioned execution validation. An old object's
  // invocation overload need not be a supported constructor.
  binding->execute_binding_with_state(context, args, state);
}
} // namespace detail

class Registry;

template <class Contract> struct Provider {
  using Supports = std::function<Support(const Context &, const typename Contract::Args &,
                                         const typename Contract::Attrs &)>;
  std::string id;
  std::string contract_hash;
  Supports supports;
  std::function<std::unique_ptr<Kernel<Contract>>(
      const Context &, const typename Contract::Args &,
      const typename Contract::Attrs &)>
      prepare;
  // A declared device limits selection to that device type. An omitted device
  // is agnostic and leaves backend eligibility to the supports callback.
  std::optional<Device::Type> device = std::nullopt;
};

struct ProviderBase {
  virtual ~ProviderBase() = default;
  virtual std::type_index contract_type() const = 0;
  virtual std::string contract_key() const = 0;
  virtual std::string contract_hash() const = 0;
  virtual std::optional<Device::Type> declared_device() const = 0;
};

template <class Contract> struct ProviderHolder final : ProviderBase {
  static_assert(std::is_same_v<Contract, std::decay_t<Contract>>, "expected an unqualified contract");
  struct Composition {
    std::function<Support(const Registry &, const Context &,
                          const typename Contract::Args &, const typename Contract::Attrs &)> supports;
    std::function<std::unique_ptr<Kernel<Contract>>(
        const Registry &, const Context &, const typename Contract::Args &,
        const typename Contract::Attrs &)> prepare;
  };
  explicit ProviderHolder(Provider<Contract> value, std::unique_ptr<Composition> composition = {})
      : value(std::move(value)), composition(std::move(composition)) {}
  std::type_index contract_type() const override { return typeid(Contract); }
  std::string contract_key() const override { return Contract::key; }
  std::string contract_hash() const override { return Contract::hash; }
  std::optional<Device::Type> declared_device() const override {
    return value.device;
  }
  Provider<Contract> value;
  std::unique_ptr<Composition> composition;
};

// A contract may compare live argument metadata without allocating a second
// snapshot. Preparation/cache keys still own their complete metadata values.
template <class Contract, class = void>
struct HasBorrowedMetadataMatches : std::false_type {};

template <class Contract>
struct HasBorrowedMetadataMatches<
    Contract, std::void_t<decltype(Contract::matches_metadata(
                  std::declval<const typename Contract::Args &>(),
                  std::declval<const typename Contract::Metadata &>()))>>
    : std::true_type {};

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
  bool available() const noexcept { return false; }
  std::size_t workspace_size_in_bytes() const { return 0; }
};

template <class Contract>
class PreparedBindingSlot<Contract,
                          std::void_t<typename Contract::ExecutionFamily>> {
  friend class Plan<Contract>;
  using Family = typename Contract::ExecutionFamily;
  explicit PreparedBindingSlot(Kernel<Contract> *kernel)
      : binding_(kernel->prepared_execution_binding()),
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
  bool available() const noexcept { return binding_ != nullptr; }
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
  struct StrictState {
    typename Contract::Metadata metadata;
    typename Contract::Attrs attrs;
    StrictState(const typename Contract::Args &args,
                const typename Contract::Attrs &value)
        : metadata(Contract::metadata(args)), attrs(value) {}
  };
  inline static constexpr bool kNothrowMoveAssignment =
      std::is_nothrow_move_assignable_v<std::optional<StrictState>> &&
      std::is_nothrow_move_assignable_v<Device>;

public:
  Plan(Plan &&) = default;
  Plan &operator=(Plan &&other) noexcept(kNothrowMoveAssignment) {
    if (this == &other)
      return *this;
    // Old kernels and partially replaced strict state may borrow resources
    // retained by their provider. Keep that anchor through both assignment
    // and catch cleanup, even when their Registry no longer exists.
    auto previous_provider = std::move(provider_);
    const auto assign = [&] {
      provider_ = std::move(other.provider_);
      binding_ = std::move(other.binding_);
      kernel_ = std::move(other.kernel_);
      strict_ = std::move(other.strict_);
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
        strict_.reset();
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
    detail::run_prepared_binding<Family>(
        binding_.template get<Family>(), prepared_device_,
        binding_.workspace_size_in_bytes(), context, args, state);
  }
  // Composition can check each prepared child before submitting the first.
  // This uses the frozen plan and the live bindings without selecting a provider.
  void validate_execution(const Context &context,
                          const typename Contract::Args &args) const {
    auto support = execution_support(context, args);
    if (!support) throw std::invalid_argument(support.reason);
  }

  // A false result is exclusively a pre-submission eligibility miss. A
  // provider exception must propagate, even if submission was only partial.
  bool run_if_supported(const Context &context, const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs) {
    require_strict();
    if (!(attrs == strict_->attrs) || !execution_support(context, args)) return false;
    kernel_->execute(context, args, strict_->attrs);
    return true;
  }

private:
  Support execution_support(const Context &context, const typename Contract::Args &args) const {
    require_strict();
    if (configuration_updated_)
      return Support::No("binding configuration update invalidated strict execution");
    auto valid = Contract::validate(context, args, strict_->attrs, true);
    if (!valid) return valid;
    if (!MetadataMatches<Contract>::get(args, strict_->metadata))
      return Support::No("prepared tensor metadata changed");
    if (context.device != prepared_device_)
      return Support::No("execution differs from prepared device");
    auto binding = kernel_->binding_support(context);
    if (!binding) return binding;
    auto support = provider_->value.supports(context, args, strict_->attrs);
    if (!support) return support;
    const auto required = workspace_size_in_bytes();
    if (required &&
        (!context.workspace || context.workspace_size_in_bytes < required))
      return Support::No("missing or undersized plan workspace");
    return Support::Yes();
  }

public:
  // Plans are non-reentrant. Before moving a plan to another stream, order
  // that stream after earlier submissions so it can reuse plan-owned scratch.
  // Bindings can change addresses, not metadata.
  // Direct execution requires the caller to supply workspace.
  void run(const Context &context, const typename Contract::Args &args) {
    validate_execution(context, args);
    // Intentionally no catch/retry: execution may already have side effects.
    kernel_->execute(context, args, strict_->attrs);
  }
  void run(const Context &context, const typename Contract::Args &args,
           const typename Contract::Attrs &attrs) {
    require_strict();
    if (!(attrs == strict_->attrs))
      throw std::invalid_argument("prepared attributes changed");
    run(context, args);
  }
  // Convenience submission; the lease lives through submission. Its owner
  // must defer reuse for asynchronous devices, as in InfiniRT/LM's protocol.
  void call(const Context &context, const typename Contract::Args &args) {
    require_strict();
    const auto bytes = workspace_size_in_bytes();
    if (!bytes || context.workspace || context.workspace_size_in_bytes ||
        context.device != prepared_device_) {
      run(context, args);
      return;
    }
    auto lease = context.lease(bytes);
    auto invocation = context;
    invocation.workspace = lease.data.get();
    invocation.workspace_size_in_bytes = lease.size_in_bytes;
    run(invocation, args);
  }

private:
  friend class Registry;
  friend class experimental::tuning::PreparedChoice<Contract>;
  Plan(std::shared_ptr<const ProviderHolder<Contract>> provider,
       std::unique_ptr<Kernel<Contract>> kernel, const Context &context,
       StrictState &&state)
      : provider_(std::move(provider)), binding_(kernel.get()),
        kernel_(std::move(kernel)), strict_(std::move(state)), prepared_device_(context.device) {}
  Plan(std::shared_ptr<const ProviderHolder<Contract>> provider,
       std::unique_ptr<Kernel<Contract>> kernel, const Context &context,
       const typename Contract::Args &args,
       const typename Contract::Attrs &attrs, bool binding_only = false)
      : provider_(std::move(provider)), binding_(kernel.get()),
        kernel_(std::move(kernel)), prepared_device_(context.device) {
    // A qualified binding owns its preparation state. Ordinary preparation
    // and unqualified kernels still need the strict snapshot.
    if (!binding_only || !binding_.available())
      strict_.emplace(args, attrs);
  }
  void require_strict() const {
    if (!kernel_ || !strict_)
      throw std::invalid_argument(
          "prepared plan has no strict execution snapshot");
  }
  std::shared_ptr<const ProviderHolder<Contract>> provider_;
  // Transfer and clear the binding before transferring kernel ownership. If a
  // later metadata move throws, the moved-from Plan cannot retain a dangling
  // binding to the destroyed destination kernel.
  detail::PreparedBindingSlot<Contract> binding_;
  std::unique_ptr<Kernel<Contract>> kernel_;
  std::optional<StrictState> strict_;
  bool configuration_updated_ = false;
  Device prepared_device_;
};

namespace detail {
// A product profile can require explicit defaults for its selected contracts.
// Registry owns the profile for the lifetime of the frozen assembly.
class RegistryProfile {
public:
  virtual ~RegistryProfile() = default;
  virtual void prepare_freeze() {}
  virtual bool requires_explicit_default(std::string_view contract_key) const = 0;
};
} // namespace detail

// Execution cost depends on how the plan will be used, not on the API spelling.
enum class Use { Immediate, Cached, Retained };

// A domain extends a public entry. Only a reviewed, self-contained domain
// can also serve as the entry in a product with no applicable primary.
enum class DomainRole { Extension, Standalone };

class Registry {
  friend struct detail::FixedProviderAccess;

public:
  // Assembly metadata is owned by this registry. A failed type check must
  // never reinterpret another product's profile, even during registration.
  template <class Profile> Profile *edit_profile() {
    require_mutable();
    return checked_profile<Profile>();
  }
  template <class Profile> Profile &install_profile(std::unique_ptr<Profile> profile) {
    require_mutable();
    if (!profile || profile_)
      throw std::invalid_argument("empty or duplicate registry profile");
    auto &result = *profile;
    profile_ = std::move(profile);
    return result;
  }
  template <class Profile> const Profile *profile() const {
    require_frozen();
    return checked_profile<Profile>();
  }
  template <class C> std::string default_id(Device::Type device) const {
    require_frozen();
    return select<C>(Context(Device(device, 0)), {})->value.id;
  }

  // Stable, read-only registration metadata for assembly indexes. Linked
  // recipes remain lazy. A view can only resolve through its owning registry.
  class ProviderRef {
    friend class Registry;
    std::shared_ptr<const int> identity_;
    const std::shared_ptr<const ProviderBase> *dynamic_ = nullptr;
    detail::FixedProviderReference fixed_;
    void check(const Registry &registry) const {
      if (!*this || identity_ != registry.cache_identity_)
        throw std::invalid_argument("foreign or empty provider reference");
    }
  public:
    explicit operator bool() const { return dynamic_ || bool(fixed_); }
    bool fixed() const { return bool(fixed_); }
    const void *identity() const {
      return fixed_ ? static_cast<const void *>(fixed_.descriptor) : static_cast<const void *>(dynamic_);
    }
    bool matches(const Registry &registry, std::string_view key,
                 const std::type_info *type = nullptr) const {
      check(registry);
      if (fixed_)
        return fixed_->contract_key == key && (!type || fixed_->contract_type() == *type);
      return (*dynamic_)->contract_key() == key && (!type || (*dynamic_)->contract_type() == *type);
    }
    const std::shared_ptr<const ProviderBase> &owner(const Registry &registry) const {
      registry.require_frozen();
      check(registry);
      return fixed_ ? fixed_.get() : *dynamic_;
    }
    template <class C> const ProviderHolder<C> &typed(const Registry &registry) const {
      check(registry);
      if (fixed_ && fixed_->contract_type() != std::type_index(typeid(C)))
        throw std::invalid_argument("provider belongs to another contract");
      return checked_holder<C>(*owner(registry));
    }
  };

  ProviderRef registration(std::string_view id) const {
    ProviderRef result;
    result.identity_ = cache_identity_;
    if (auto it = providers_.find(id); it != providers_.end())
      result.dynamic_ = &it->second;
    else
      result.fixed_ = fixed_catalogs_.find_id(id);
    return result;
  }

  // A profile may order candidates before structural validation. Keep the
  // successful capability check local to this invocation. The continuation
  // may request a strict plan or just an available execution binding.
  template <class C, class Choose, class Finish>
  auto prepare_from_profile(const Context &ctx, const typename C::Args &args,
                            const typename C::Attrs &attrs, Choose choose, Finish finish) const {
    require_frozen();
    std::shared_ptr<const ProviderHolder<C>> accepted;
    std::shared_ptr<const void> resource = choose([&](const ProviderRef &ref) {
      if (accepted) throw std::logic_error("multiple accepted providers");
      const auto &candidate = ref.typed<C>(*this);
      if (!explicit_only(C::key))
        throw std::invalid_argument("contract is outside the registry profile");
      if (candidate.value.device && *candidate.value.device != ctx.device.type()) return false;
      if (!check_preparation(candidate, ctx, args, attrs)) return false;
      accepted = {ref.owner(*this), &candidate};
      return true;
    });
    if (!accepted) throw std::invalid_argument("profile selected no provider");
    auto valid = C::validate(ctx, args, attrs, false);
    if (!valid) throw std::invalid_argument(valid.reason);
    // A profile can supply additional lifetime dependencies but can never
    // substitute a provider or its ownership after qualification.
    if (resource) {
      using Anchor = std::pair<std::shared_ptr<const ProviderBase>, std::shared_ptr<const void>>;
      auto anchor = std::make_shared<Anchor>(accepted, std::move(resource));
      accepted = {anchor, accepted.get()};
    }
    return finish(std::shared_ptr<const ProviderBase>(accepted), [&](bool binding_only) {
      if (!accepted) throw std::logic_error("provider already prepared");
      auto provider = std::move(accepted);
      auto kernel = make_kernel<C>(provider, ctx, args, attrs);
      return Plan<C>(std::move(provider), std::move(kernel), ctx, args, attrs, binding_only);
    });
  }

  Registry() = default;
  Registry(const Registry &) = delete;
  Registry &operator=(const Registry &) = delete;
  const std::shared_ptr<const int> &cache_identity() const {
    return cache_identity_;
  }
  std::size_t cache_generation() const {
    return cache_generation_->load(std::memory_order_acquire);
  }
  std::shared_ptr<const std::atomic<std::size_t>> cache_epoch() const {
    return cache_generation_;
  }
  void clear_plan_cache() const {
    // The owner has drained all users, including captured graphs. Publish
    // retirement even if this registry will never be looked up again.
    cache_generation_->fetch_add(1, std::memory_order_release);
  }
  template <class Contract> void add(Provider<Contract> provider) {
    add_provider(std::move(provider), {});
  }
  // Source extensions participate in the same freeze as linked providers.
  // A new primary cannot shadow a portable implementation or a product slot.
  template <class Contract> void add_primary(Provider<Contract> provider) {
    require_mutable();
    const auto device = provider.device;
    if (!device)
      throw std::invalid_argument("primary requires a device");
    fixed_catalogs_.each_provider([&](const auto &record) {
      if (record.contract_key == Contract::key && (!record.device || record.device == device))
        throw std::invalid_argument("primary conflicts with fixed contract");
    });
    const auto current = registration_contracts_.find(Contract::key);
    if (current != registration_contracts_.end()) {
      for (const auto &[id, other] : providers_) {
        if (other->contract_type() == std::type_index(typeid(Contract)) &&
            (!other->declared_device() || other->declared_device() == device) &&
            !current->second.is_variant(other.get()))
          throw std::invalid_argument("primary conflicts with registered contract");
      }
    }
    add(std::move(provider));
  }
  template <class Contract> void add_variant(Provider<Contract> provider) {
    add_provider(std::move(provider), {}, true);
  }
  template<class C> bool has_implementation(Device::Type device) const {
    for (const auto &entry : providers_) {
      const auto &p = *entry.second;
      if (p.contract_type() == std::type_index(typeid(C)) &&
          (!p.declared_device() || *p.declared_device() == device)) return true;
    }
    std::vector<std::string> fixed;
    append_fixed_provider_ids<C>(fixed, device);
    return !fixed.empty();
  }
  // Domain extensions are considered only when the chosen default rejects
  // the binding. They never intercept a pinned ID or an execution failure.
  template<class C> void add_domain(Provider<C> provider, DomainRole role = DomainRole::Extension) {
    if (!provider.device) throw std::invalid_argument("domain requires a device");
    const auto key = std::make_pair(std::type_index(typeid(C)), *provider.device);
    const auto id = provider.id;
    add_variant(std::move(provider));
    domains_[key].push_back(id);
    if (role == DomainRole::Standalone)
      registration_contracts_.at(C::key).standalone.push_back(id);
  }
  template<class C> using Online = bool (*)(const Registry &, const Context &,
      const typename C::Args &, const typename C::Attrs &, const std::vector<std::string> &);

  template<class C> void add_challenger(Provider<C> provider, Online<C> invoke) {
    if (!provider.device || !invoke) throw std::invalid_argument("invalid online candidate");
    const auto key = std::make_pair(std::type_index(typeid(C)), *provider.device);
    const auto id = provider.id;
    add_variant(std::move(provider));
    auto &group = online_[key];
    group.ids.push_back(id);
    group.invoke = std::make_shared<Online<C>>(invoke);
  }
  template<class C>
  bool invoke_online(const Context &ctx, const typename C::Args &args,
                     const typename C::Attrs &attrs, const Policy &policy) const {
    if (online_.empty() || !policy.provider_id.empty() ||
        has_selector<C>(ctx.device.type()) || !active_compositions().empty()) return false;
    require_frozen();
    return invoke_challengers<C>(ctx, args, attrs);
  }
private:
  template<class C>
  bool invoke_challengers(const Context &ctx, const typename C::Args &args,
                          const typename C::Attrs &attrs) const {
    if (online_.empty() || explicit_only(C::key)) return false;
    const auto it = online_.find({std::type_index(typeid(C)), ctx.device.type()});
    return it != online_.end() && (*static_cast<const Online<C> *>(it->second.invoke.get()))(
        *this, ctx, args, attrs, it->second.ids);
  }
public:
  // Some implementations require a stricter address alignment than the
  // default. They may serve an explicit policy, an immediate invocation, or
  // a projection which retains the original implementation for rebindings.
  // Mark the provider before choosing its registration role. This also
  // preserves the restriction through source and online registration.
  template <class Contract>
  static Provider<Contract> limit_bindings(Provider<Contract> provider) {
    if (provider.supports)
      provider.supports = BindingLimited<Contract>{std::move(provider.supports)};
    return provider;
  }
  template <class Contract> void add_binding_limited(Provider<Contract> provider) {
    add(limit_bindings(std::move(provider)));
  }
  // A limited alternative must also stay out of implicit default inference.
  template <class Contract> void add_binding_limited_variant(Provider<Contract> provider) {
    add_variant(limit_bindings(std::move(provider)));
  }
  void add(detail::LinkedProvider provider) {
    provider.attach_(*this);
  }
  // Binding checks run during qualification, preparation, and execution.
  // Child resolution is scoped to the calling Registry during qualification
  // and preparation. The returned kernel owns its already prepared plans.
  template <class Contract, class CheckChildren, class Prepare>
  void add_composed(std::string id, Device::Type device,
                    typename Provider<Contract>::Supports check_binding,
                    CheckChildren check_children, Prepare prepare) {
    using Composition = typename ProviderHolder<Contract>::Composition;
    auto composition = std::make_unique<Composition>(
        Composition{std::move(check_children), std::move(prepare)});
    add_provider<Contract>(
        {std::move(id), Contract::hash, std::move(check_binding), {}, device},
        std::move(composition));
  }

private:
  template <class Contract> struct BindingLimited {
    typename Provider<Contract>::Supports supports;
    Support operator()(const Context &ctx, const typename Contract::Args &args,
                       const typename Contract::Attrs &attrs) const {
      return supports(ctx, args, attrs);
    }
  };
  template <class Contract> static bool binding_limited(const ProviderHolder<Contract> &provider) {
    return provider.value.supports.template target<BindingLimited<Contract>>() != nullptr;
  }

  void attach_fixed_catalog(detail::FixedProviderCatalogView catalog) {
    require_mutable();
    for (std::size_t i = 0; i < catalog.size; ++i) {
      const auto &record = catalog.descriptors[catalog.by_id[i]];
      if (record.id.empty() || record.contract_key.empty() ||
          record.contract_hash.empty())
        throw std::invalid_argument("incomplete fixed provider descriptor");
      if ((i != 0 && record.id == catalog.descriptors[catalog.by_id[i - 1]].id) ||
          providers_.find(record.id) != providers_.end() || fixed_catalogs_.find_id(record.id))
        throw std::invalid_argument("duplicate provider ID: " + std::string(record.id));

      const auto &contract = catalog.descriptors[catalog.by_contract[i]];
      if (i != 0) {
        const auto &previous = catalog.descriptors[catalog.by_contract[i - 1]];
        if (contract.contract_key == previous.contract_key) {
          if (contract.contract_type() != previous.contract_type() ||
              contract.contract_hash != previous.contract_hash)
            throw std::invalid_argument("conflicting public contract identity");
          continue;
        }
      }
      const auto dynamic = registration_contracts_.find(contract.contract_key);
      if (dynamic != registration_contracts_.end() &&
          (dynamic->second.representative->contract_type() != contract.contract_type() ||
           dynamic->second.representative->contract_hash() != contract.contract_hash))
        throw std::invalid_argument("conflicting public contract identity");
      if (const auto *fixed = fixed_catalogs_.find_contract(contract.contract_key);
          fixed && (fixed->contract_type() != contract.contract_type() ||
                    fixed->contract_hash != contract.contract_hash))
        throw std::invalid_argument("conflicting public contract identity");
    }
    fixed_catalogs_.append(catalog);
  }

  template <class Contract>
  void add_provider(Provider<Contract> provider,
                    std::unique_ptr<typename ProviderHolder<Contract>::Composition> composition,
                    bool variant = false) {
    require_mutable();
    if (provider.id.empty() || !provider.supports ||
        (composition ? !composition->supports || !composition->prepare : !provider.prepare))
      throw std::invalid_argument("incomplete provider descriptor");
    if (provider.contract_hash != Contract::hash)
      throw std::invalid_argument("provider contract fingerprint mismatch");
    if (providers_.count(provider.id) || fixed_catalogs_.find_id(provider.id))
      throw std::invalid_argument("duplicate provider ID: " + provider.id);
    const auto contract = registration_contracts_.find(Contract::key);
    if (contract != registration_contracts_.end() &&
        (contract->second.representative->contract_type() != std::type_index(typeid(Contract)) ||
         contract->second.representative->contract_hash() != Contract::hash))
      throw std::invalid_argument("conflicting public contract identity");
    if (const auto *fixed = fixed_catalogs_.find_contract(Contract::key);
        fixed && (fixed->contract_type() != std::type_index(typeid(Contract)) ||
                  fixed->contract_hash != Contract::hash))
      throw std::invalid_argument("conflicting public contract identity");
    auto id = provider.id;
    auto holder = std::make_shared<ProviderHolder<Contract>>(
        std::move(provider), std::move(composition));
    const auto inserted = providers_.emplace(std::move(id), std::move(holder)).first;
    try {
      auto record = contract;
      if (record == registration_contracts_.end())
        record = registration_contracts_.emplace(Contract::key,
            Registration{inserted->second.get(), {}, {}}).first;
      if (variant)
        record->second.variants.push_back(inserted->second.get());
    } catch (...) {
      if (contract == registration_contracts_.end())
        registration_contracts_.erase(Contract::key);
      providers_.erase(inserted);
      throw;
    }
  }

  std::optional<Device::Type>
  check_default(const std::string &key, const std::string &id,
                const char *error) const {
    if (const auto fixed = fixed_catalogs_.find_id(id)) {
      if (fixed->contract_key != key)
        throw std::invalid_argument(error);
      return fixed->device;
    }
    const auto found = providers_.find(id);
    if (found == providers_.end() || found->second->contract_key() != key)
      throw std::invalid_argument(error);
    return found->second->declared_device();
  }

public:
  template <class Contract> void set_default(std::string provider_id) {
    set_default(Contract::key, std::move(provider_id));
  }
  template <class Contract>
  void set_default(Device::Type device, std::string provider_id) {
    set_default(Contract::key, device, std::move(provider_id));
  }
  void set_default(const std::string &contract_key, Device::Type device,
                   std::string provider_id) {
    require_mutable();
    const auto declared = check_default(
        contract_key, provider_id, "device default provider does not implement contract");
    if (declared && *declared != device)
      throw std::invalid_argument(
          "device default differs from provider's declared device");
    auto &policies = device_defaults_[contract_key];
    if (!policies.emplace(device, std::move(provider_id)).second)
      throw std::invalid_argument(
          "duplicate device default policy for contract");
  }
  void set_default(const std::string &contract_key, std::string provider_id) {
    require_mutable();
    check_default(contract_key, provider_id,
                  "default provider does not implement contract");
    if (defaults_.count(contract_key))
      throw std::invalid_argument("duplicate default policy for contract");
    defaults_[contract_key] = std::move(provider_id);
  }
  void freeze() { freeze_with_candidates({}); }
  // Alternative implementations are available by explicit ID, but must
  // neither create nor suppress an inferred product default.
  void freeze_with_candidates(const std::set<std::string, std::less<>> &alternatives) {
    require_mutable();
    for (const auto &id : alternatives)
      if (!providers_.count(id) && !fixed_catalogs_.find_id(id))
        throw std::invalid_argument("unknown alternative provider: " + id);
    if (profile_)
      profile_->prepare_freeze();
    struct Candidates {
      std::vector<std::string> agnostic;
      std::map<Device::Type, std::vector<std::string>> by_device;
    };
    std::map<std::string, Candidates, std::less<>> candidates;
    if (profile_) {
      // An assembly profile publishes only explicit defaults for the
      // contracts it owns. Omit their candidate groups altogether.
      for (const auto &entry : registration_contracts_)
        if (!profile_->requires_explicit_default(entry.first))
          candidates.try_emplace(entry.first);
      fixed_catalogs_.each_contract([&](std::string_view key) {
        if (!profile_->requires_explicit_default(key))
          candidates.try_emplace(std::string(key));
      });
    }
    if (!profile_ || !candidates.empty()) {
      for (const auto &[id, provider] : providers_) {
        if (alternatives.count(id))
          continue;
        auto key = provider->contract_key();
        if (registration_contracts_.at(key).is_variant(provider.get()))
          continue;
        const auto group = profile_ ? candidates.find(key)
                                    : candidates.try_emplace(std::move(key)).first;
        if (group == candidates.end())
          continue;
        if (const auto device = provider->declared_device())
          group->second.by_device[*device].push_back(id);
        else
          group->second.agnostic.push_back(id);
      }
      // A standalone domain is still a variant. Keep its priority below
      // *all* ordinary providers, including device-agnostic registrations.
      for (const auto &[key, registration] : registration_contracts_) {
        if (!profile_ && !registration.standalone.empty()) candidates.try_emplace(key);
      }
      fixed_catalogs_.each_provider([&](const auto &record) {
        if (alternatives.count(record.id))
          return;
        auto group = candidates.find(record.contract_key);
        if (!profile_ && group == candidates.end())
          group = candidates.try_emplace(std::string(record.contract_key)).first;
        if (group == candidates.end())
          return;
        if (const auto device = record.device)
          group->second.by_device[*device].emplace_back(record.id);
        else
          group->second.agnostic.emplace_back(record.id);
      });
    }
    if (!candidates.empty()) {
      auto resolved = defaults_;
      auto resolved_devices = device_defaults_;
      for (const auto &[key, group] : candidates) {
        std::optional<Device::Type> global_device;
        if (const auto global = defaults_.find(key); global != defaults_.end()) {
          if (const auto fixed = fixed_catalogs_.find_id(global->second))
            global_device = fixed->device;
          else
            global_device = providers_.at(global->second)->declared_device();
          if (!global_device)
            continue;
        } else {
          if (group.agnostic.size() > 1 && !device_defaults_.count(key))
            throw std::invalid_argument(
                "ambiguous providers require an explicit default: " + key);
          if (group.agnostic.size() == 1)
            resolved.emplace(key, group.agnostic.front());
        }
        for (const auto &[device, ids] : group.by_device) {
          if (ids.size() == 1 && device != global_device)
            resolved_devices[key].try_emplace(device, ids.front());
        }
        const auto dynamic = registration_contracts_.find(key);
        if (dynamic == registration_contracts_.end() || !group.agnostic.empty()) continue;
        std::map<Device::Type, const std::string *> standalone;
        for (const auto &id : dynamic->second.standalone) {
          if (alternatives.count(id)) continue;
          const auto device = *providers_.at(id)->declared_device();
          if (device == global_device || group.by_device.count(device)) continue;
          auto [it, unique] = standalone.emplace(device, &id);
          if (!unique) it->second = nullptr;
        }
        for (const auto &[device, id] : standalone)
          if (id) resolved_devices[key].try_emplace(device, *id);
      }
      defaults_ = std::move(resolved);
      device_defaults_ = std::move(resolved_devices);
    }
    // Keep only variant membership when a deployment selector is active.
    if (selectors_.empty()) {
      registration_contracts_.clear();
    } else {
      for (auto it = registration_contracts_.begin(); it != registration_contracts_.end();) {
        if (it->second.variants.empty()) it = registration_contracts_.erase(it);
        else ++it;
      }
    }
    frozen_ = true;
  }
  bool frozen() const { return frozen_; }
  // Policy introspection only. A default may still reject a specific binding.
  bool has_default(const std::string &key, Device::Type device) const {
    require_frozen();
    const auto by_device = device_defaults_.find(key);
    if (by_device != device_defaults_.end() && by_device->second.count(device))
      return true;
    const auto global = defaults_.find(key);
    if (global == defaults_.end())
      return false;
    const auto declared = check_default(key, global->second, "invalid default");
    return !declared || *declared == device;
  }
  // A product may explicitly pin a domain or infer a standalone one.
  // Introspection is cold and must not instantiate a fixed provider.
  bool has_domain_default(const std::string &key, Device::Type device) const {
    if (!has_default(key, device)) return false;
    const auto device_map = device_defaults_.find(key);
    const auto &id = device_map != device_defaults_.end() && device_map->second.count(device)
                         ? device_map->second.at(device) : defaults_.at(key);
    const auto provider = providers_.find(id);
    if (provider == providers_.end()) return false;
    const auto group = domains_.find({provider->second->contract_type(), device});
    return group != domains_.end() &&
           std::find(group->second.begin(), group->second.end(), id) != group->second.end();
  }
  template <class Contract>
  bool is_composed(const std::string &id, Device::Type device) const {
    require_frozen();
    try {
      return bool(lookup<Contract>(id, device)->composition);
    } catch (const std::invalid_argument &) {
      return false;
    }
  }
  std::size_t registered_provider_count() const {
    require_frozen();
    return providers_.size() + fixed_catalogs_.size();
  }
  template<class Contract> bool is_tuning_variant(const std::string &id) const {
    require_frozen();
    const auto provider = providers_.find(id);
    const auto contract = registration_contracts_.find(Contract::key);
    return provider != providers_.end() && contract != registration_contracts_.end() &&
           contract->second.is_variant(provider->second.get());
  }
  template <class Contract> std::vector<std::string> provider_ids() const {
    require_frozen();
    std::vector<std::string> result;
    for (const auto &entry : providers_)
      if (entry.second->contract_type() == std::type_index(typeid(Contract)))
        result.push_back(entry.first);
    append_fixed_provider_ids<Contract>(result, {});
    return result;
  }
  template <class Contract>
  std::vector<std::string> provider_ids(Device::Type device) const {
    require_frozen();
    std::vector<std::string> result;
    for (const auto &entry : providers_) {
      // Match has_implementation across shared library boundaries. Optimized
      // casts to a final holder can compare local vtable addresses on macOS.
      const auto &provider = *entry.second;
      if (provider.contract_type() == std::type_index(typeid(Contract)) &&
          (!provider.declared_device() || *provider.declared_device() == device))
        result.push_back(entry.first);
    }
    append_fixed_provider_ids<Contract>(result, device);
    return result;
  }
  template <class Contract>
  Support can_prepare(const Context &ctx, const typename Contract::Args &args,
                      const typename Contract::Attrs &attrs,
                      const Policy &policy = {}) const {
    std::shared_ptr<const ProviderHolder<Contract>> provider;
    return check_binding<Contract>(ctx, args, attrs, policy, provider);
  }

  // Same preflight as can_prepare, including ordered domain extensions. The
  // ID is cleared on rejection. No kernel is prepared. Automatic selectors
  // and cached plans may differ, so always check the actual Plan at execution.
  template <class Contract>
  Support can_prepare_with_id(const Context &ctx, const typename Contract::Args &args,
                              const typename Contract::Attrs &attrs, const Policy &policy,
                              std::string &id) const {
    std::shared_ptr<const ProviderHolder<Contract>> provider;
    auto status = check_binding<Contract>(ctx, args, attrs, policy, provider);
    if (status) id = provider->value.id;
    else id.clear();
    return status;
  }

private:
  template <class Contract>
  Support check_binding(const Context &ctx, const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs, const Policy &policy,
                        std::shared_ptr<const ProviderHolder<Contract>> &provider) const {
    require_frozen();
    auto valid = Contract::validate(ctx, args, attrs, false);
    if (!valid)
      return valid;
    try {
      provider = select<Contract>(ctx, policy);
    } catch (const std::invalid_argument &error) {
      return Support::No(error.what());
    }
    return qualify(provider, ctx, args, attrs, policy.provider_id.empty());
  }

public:
  // A detached replacement cannot recheck a composition's children if
  // the original Registry no longer exists. Never advertise such a swap.
  template <class Contract> bool replaceable(const Context &ctx) const {
    require_frozen();
    try {
      return replaceable(*select<Contract>(ctx, {}));
    } catch (const std::invalid_argument &) {
      return false;
    }
  }
  template <class Contract>
  bool can_replace(const Context &ctx, const typename Contract::Args &args,
                   const typename Contract::Attrs &attrs, const Policy &candidate,
                   bool allow_limited = false) const {
    require_frozen();
    if (candidate.provider_id.empty() || !Contract::validate(ctx, args, attrs, false))
      return false;
    std::shared_ptr<const ProviderHolder<Contract>> baseline, provider;
    try {
      baseline = select<Contract>(ctx, {});
      provider = select<Contract>(ctx, candidate);
    } catch (const std::invalid_argument &) {
      return false;
    }
    return replaceable(*baseline) && check_preparation(*baseline, ctx, args, attrs) &&
           eligible_candidate(*provider, ctx, args, attrs, allow_limited);
  }
  // Assembly-owned strategies are immutable after freeze. A missing decision
  // means no provider construction or submission has started.
  template <class Contract>
  using Selector = std::function<std::optional<Plan<Contract>>(
      const Registry &, const Context &, const typename Contract::Args &,
      const typename Contract::Attrs &, Use, std::optional<bool>)>;

  template <class Contract>
  void install_selector(Device::Type device, Selector<Contract> select_plan) {
    require_mutable();
    static_assert(std::is_same_v<Contract, std::decay_t<Contract>>, "expected an unqualified contract");
    if (!select_plan || !selectors_.emplace(
          std::make_pair(std::type_index(typeid(Contract)), device),
          std::make_shared<const Selector<Contract>>(std::move(select_plan))).second)
      throw std::invalid_argument("empty or duplicate automatic selection strategy");
  }

  // A measured preference returns an ID, never a prepared kernel. It is
  // restricted to one-shot calls with the original arguments. All retained
  // and captured uses still enter the ordinary selection machinery.
  template<class C>
  using ImmediateMatch = std::function<bool(const typename C::Args &, const typename C::Attrs &)>;

private:
  template<class C> struct ImmediateChoice {
    Policy policy;
    ImmediateMatch<C> match;
    std::optional<Plan<C>> operator()(const Registry &r, const Context &ctx,
        const typename C::Args &a, const typename C::Attrs &v,
        Use use, std::optional<bool> capture) const {
      if (use != Use::Immediate || capture.has_value() || !match(a, v))
        return std::nullopt;
      auto candidate = r.immediate_candidate<C>(ctx, policy);
      if (!candidate || !r.eligible_candidate(*candidate, ctx, a, v, true))
        return std::nullopt;
      auto kernel = r.make_kernel<C>(candidate, ctx, a, v);
      return Plan<C>(std::move(candidate), std::move(kernel), ctx, a, v);
    }
  };

  template<class C>
  std::shared_ptr<const ProviderHolder<C>> immediate_candidate(
      const Context &ctx, const Policy &policy) const {
    try {
      return lookup<C>(policy.provider_id, ctx.device.type());
    } catch (const std::invalid_argument &) {
      return {};
    }
  }

public:
  template<class C> void install_immediate_preference(
      Device::Type device, Policy policy, ImmediateMatch<C> match) {
    if (!match || policy.provider_id.empty())
      throw std::invalid_argument("incomplete immediate preference");
    install_selector<C>(device, ImmediateChoice<C>{std::move(policy), std::move(match)});
  }

  // Immediate choices never escape as Plans. Avoid preparing the default
  // first, copying its metadata and requalifying a foreign Plan. A miss
  // before preparation still permits the online race or the fixed default.
  template<class C>
  void invoke(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v,
              const Policy &policy = {}) const {
    require_frozen();
    if (policy.provider_id.empty() && !selectors_.empty() && active_compositions().empty()) {
      const auto it = selectors_.find({std::type_index(typeid(C)), ctx.device.type()});
      if (it != selectors_.end()) {
        const auto &selector = *static_cast<const Selector<C> *>(it->second.get());
        if (const auto *choice = selector.template target<ImmediateChoice<C>>()) {
          auto valid = C::validate(ctx, a, v, false);
          if (!valid) throw std::invalid_argument(valid.reason);
          if (choice->match(a, v) && !explicit_only(C::key)) {
            auto baseline = select<C>(ctx, {});
            auto candidate = immediate_candidate<C>(ctx, choice->policy);
            // Resolve exactly the same supported domain as a plain call. The
            // primary may reject a layout handled by another registered domain.
            // A measured candidate alone must never widen the contract.
            if (candidate && qualify(baseline, ctx, a, v, true) &&
                replaceable(*baseline) &&
                (candidate == baseline || eligible_candidate(*candidate, ctx, a, v, true))) {
              auto kernel = make_kernel<C>(candidate, ctx, a, v);
              // A lease may change the context. Preserve the standard
              // rebind guard and keep its lifetime through submission.
              Plan<C> plan(guarded_registration(baseline, candidate), std::move(kernel), ctx, a, v);
              plan.call(ctx, a);
              return;
            }
          }
          if (invoke_challengers<C>(ctx, a, v)) return;
          auto plan = prepare_impl<C>(ctx, a, v, {}, true);
          plan.call(ctx, a);
          return;
        }
      }
    }
    if (invoke_online<C>(ctx, a, v, policy)) return;
    auto plan = prepare_for<C>(ctx, a, v, Use::Immediate, policy);
    plan.call(ctx, a);
  }

  // Cold admission probe. No native binding or canonical Args are needed
  // when the assembly has no matching deployment strategy.
  template <class Contract>
  bool has_selector(Device::Type device) const {
    return !selectors_.empty() &&
        selectors_.find({std::type_index(typeid(Contract)), device}) != selectors_.end();
  }

  template <class Contract>
  std::optional<Plan<Contract>> try_automatic(
      const Context &ctx, const typename Contract::Args &args,
      const typename Contract::Attrs &attrs, Use use,
      std::optional<bool> require_capture = {}) const {
    require_frozen();
    static_assert(std::is_same_v<Contract, std::decay_t<Contract>>, "expected an unqualified contract");
    if (selectors_.empty()) return std::nullopt;
    const auto it = selectors_.find({std::type_index(typeid(Contract)), ctx.device.type()});
    if (it == selectors_.end() || !active_compositions().empty() ||
        !Contract::validate(ctx, args, attrs, false)) return std::nullopt;
    std::shared_ptr<const ProviderHolder<Contract>> baseline;
    try {
      baseline = select<Contract>(ctx, {});
    } catch (const std::invalid_argument &) {
      return std::nullopt;
    }
    if (!replaceable(*baseline) || !check_preparation(*baseline, ctx, args, attrs))
      return std::nullopt;
    auto plan = (*static_cast<const Selector<Contract> *>(it->second.get()))(
        *this, ctx, args, attrs, use, require_capture);
    if (!plan) return std::nullopt;
    plan->require_strict();
    if (plan->configuration_updated_ || plan->prepared_device_ != ctx.device ||
        !(plan->strict_->attrs == attrs) ||
        !MetadataMatches<Contract>::get(args, plan->strict_->metadata) ||
        (require_capture.value_or(false) && !plan->capture_safe()))
      throw std::invalid_argument("selector returned an incompatible plan");
    // A custom selector may return an explicitly prepared Plan. Require
    // registrations from this assembly and apply the same rebind guard as
    // prepare_preferred. Never retry after a selector has returned a Plan.
    auto provider = lookup<Contract>(plan->provider_id(), ctx.device.type());
    if (const auto *guard = plan->provider_->value.supports.template target<Guard<Contract>>()) {
      if (guard->baseline != baseline || guard->provider != provider)
        throw std::invalid_argument("selector returned a foreign plan");
    } else {
      if (plan->provider_ != provider)
        throw std::invalid_argument("selector returned a foreign plan");
      plan->provider_ = guarded_registration(baseline, provider);
    }
    // A selector can prepare with different addresses and identical metadata.
    if (!check_preparation(*provider, ctx, args, attrs))
      throw std::invalid_argument("selector returned an unsupported binding");
    if (binding_limited(*provider) && provider != baseline &&
        use != Use::Immediate && !require_capture.has_value())
      throw std::invalid_argument("selector narrowed the prepared binding domain");
    return plan;
  }

  template <class Contract>
  Plan<Contract> prepare(const Context &ctx,
                         const typename Contract::Args &args,
                         const typename Contract::Attrs &attrs,
                         const Policy &policy = {}) const {
    return prepare_for<Contract>(ctx, args, attrs, Use::Retained, policy);
  }
  template <class Contract>
  Plan<Contract> prepare_for(const Context &ctx, const typename Contract::Args &args,
                             const typename Contract::Attrs &attrs, Use use,
                             const Policy &policy = {}) const {
    require_frozen();
    if (policy.provider_id.empty() && !selectors_.empty()) {
      if (auto selected = try_automatic<Contract>(ctx, args, attrs, use))
        return std::move(*selected);
    }
    return prepare_impl<Contract>(ctx, args, attrs, policy, policy.provider_id.empty());
  }
  // Offline controls and pinned sessions must not inherit a deployment
  // preference on a miss or feed a previously chosen variant into timing.
  template <class Contract>
  Plan<Contract> prepare_fixed(const Context &ctx, const typename Contract::Args &args,
                               const typename Contract::Attrs &attrs,
                               const Policy &policy = {}) const {
    return prepare_impl<Contract>(ctx, args, attrs, policy, false);
  }
private:
  template<class C>
  Support qualify(std::shared_ptr<const ProviderHolder<C>> &provider, const Context &ctx,
                  const typename C::Args &args, const typename C::Attrs &attrs, bool extend) const {
    auto status = check_preparation(*provider, ctx, args, attrs);
    if (status || !extend || domains_.empty() || explicit_only(C::key) || !active_compositions().empty())
      return status;
    const auto it = domains_.find({std::type_index(typeid(C)), ctx.device.type()});
    if (it != domains_.end()) {
      for (const auto &id : it->second) {
        if (id == provider->value.id) continue;
        auto choice = lookup<C>(id, ctx.device.type());
        if (check_preparation(*choice, ctx, args, attrs)) {
          provider = std::move(choice);
          return Support::Yes();
        }
      }
    }
    return status;
  }
  template<class Contract>
  Plan<Contract> prepare_impl(const Context &ctx, const typename Contract::Args &args,
                              const typename Contract::Attrs &attrs, const Policy &policy,
                              bool allow_domain) const {
    require_frozen();
    auto valid = Contract::validate(ctx, args, attrs, false);
    if (!valid) throw std::invalid_argument(valid.reason);
    auto provider = select<Contract>(ctx, policy);
    auto supported = qualify(provider, ctx, args, attrs, allow_domain);
    if (!supported)
      throw std::invalid_argument(supported.reason);
    auto kernel = make_kernel<Contract>(provider, ctx, args, attrs);
    return Plan<Contract>(std::move(provider), std::move(kernel), ctx, args,
                          attrs);
  }

public:
  // Bind immutable registration records once, never kernels, streams or
  // support results. An unresolved preference is also valid for offline
  // records whose provider might be absent from the local deployment.
  template <class Contract> class Preference {
    friend class Registry;
    Policy policy_;
    Device device_;
    std::shared_ptr<const int> owner_;
    std::shared_ptr<const ProviderHolder<Contract>> baseline_, candidate_;
  public:
    Preference(Device device, Policy policy)
        : policy_(std::move(policy)), device_(device) {}
    const Policy &policy() const { return policy_; }
  };

  template <class Contract>
  Preference<Contract> resolve_preference(const Context &ctx, Policy policy) const {
    require_frozen();
    Preference<Contract> result(ctx.device, std::move(policy));
    result.baseline_ = select<Contract>(ctx, {});
    result.candidate_ = lookup<Contract>(result.policy_.provider_id, ctx.device.type());
    result.owner_ = cache_identity_;
    return result;
  }

  // Lookup borrows a preference from an immutable table. Always recheck
  // support for the current binding before any provider prepares work.
  template <class Contract, class Lookup>
  Plan<Contract> prepare_preferred(const Context &ctx, const typename Contract::Args &args,
                                   const typename Contract::Attrs &attrs, Lookup lookup_policy) const {
    return prepare_decision<Contract, false>(ctx, args, attrs, lookup_policy);
  }

  // A consumer that already owns the default implementation can keep it
  // without constructing another baseline Plan on a miss. Same selector,
  // validation and provider factory as the normal typed entry point.
  template <class Contract, class Lookup>
  std::optional<Plan<Contract>> try_prepare_preferred(
      const Context &ctx, const typename Contract::Args &args,
      const typename Contract::Attrs &attrs, Lookup lookup_policy,
      bool allow_limited = false) const {
    return prepare_decision<Contract, true>(ctx, args, attrs, lookup_policy, allow_limited);
  }

private:
  template <class Contract>
  static bool replaceable(const ProviderHolder<Contract> &baseline) {
    return !baseline.composition;
  }
  template <class Contract>
  bool eligible_candidate(const ProviderHolder<Contract> &provider, const Context &ctx,
                          const typename Contract::Args &args, const typename Contract::Attrs &attrs,
                          bool allow_limited) const {
    return (allow_limited || !binding_limited(provider)) &&
           check_preparation(provider, ctx, args, attrs);
  }
  template <class Contract> struct Guard {
    std::shared_ptr<const ProviderHolder<Contract>> baseline, provider;
    Support operator()(const Context &ctx, const typename Contract::Args &args,
                       const typename Contract::Attrs &attrs) const {
      auto eligible = baseline->value.supports(ctx, args, attrs);
      if (!eligible) return eligible;
      return provider->value.supports(ctx, args, attrs);
    }
  };
  template <class Contract>
  static std::shared_ptr<const ProviderHolder<Contract>> guarded_registration(
      const std::shared_ptr<const ProviderHolder<Contract>> &baseline,
      const std::shared_ptr<const ProviderHolder<Contract>> &provider) {
    if (provider == baseline) return provider;
    Provider<Contract> guarded{provider->value.id, provider->value.contract_hash,
                               Guard<Contract>{baseline, provider}, {}, provider->value.device};
    return std::make_shared<ProviderHolder<Contract>>(std::move(guarded));
  }
  template <class Contract, bool HasBaseline, class Lookup>
  auto prepare_decision(const Context &ctx, const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs, Lookup &lookup_policy,
                        bool allow_limited = false) const
      -> std::conditional_t<HasBaseline, std::optional<Plan<Contract>>, Plan<Contract>> {
    require_frozen();
    auto valid = Contract::validate(ctx, args, attrs, false);
    if (!valid) {
      if constexpr (HasBaseline) return std::nullopt;
      throw std::invalid_argument(valid.reason);
    }
    typename Plan<Contract>::StrictState state(args, attrs);
    const Preference<Contract> *choice = lookup_policy(std::as_const(state.metadata));
    if (choice && (choice->device_ != ctx.device ||
                   (choice->owner_ && choice->owner_ != cache_identity_)))
      choice = nullptr;
    if constexpr (HasBaseline) {
      if (!choice) return std::nullopt;
    }
    std::shared_ptr<const ProviderHolder<Contract>> baseline;
    try {
      baseline = choice && choice->owner_ ? choice->baseline_ : select<Contract>(ctx, {});
    } catch (const std::invalid_argument &) {
      if constexpr (HasBaseline) return std::nullopt;
      throw;
    }
    auto supported = check_preparation(*baseline, ctx, args, attrs);
    if (!supported) {
      if constexpr (HasBaseline) return std::nullopt;
      throw std::invalid_argument(supported.reason);
    }
    auto provider = choice ? choice->candidate_ : nullptr;
    if (choice && !choice->owner_) {
      try {
        provider = lookup<Contract>(choice->policy_.provider_id, ctx.device.type());
      } catch (const std::invalid_argument &) {
        // Missing or incompatible ID. No preparation has started.
      }
    }
    // A composed baseline may depend on the Registry for its child checks.
    // Do not let a standalone replacement outlive that capability.
    if (!provider || !replaceable(*baseline) ||
        !eligible_candidate(*provider, ctx, args, attrs, allow_limited)) {
      if constexpr (HasBaseline) return std::nullopt;
      provider = baseline;
    }
    auto execution = guarded_registration(baseline, provider);
    auto kernel = make_kernel<Contract>(provider, ctx, args, attrs);
    return Plan<Contract>(std::move(execution), std::move(kernel), ctx, std::move(state));
  }

private:
  template <class Contract>
  std::unique_ptr<Kernel<Contract>> make_kernel(
      const std::shared_ptr<const ProviderHolder<Contract>> &provider, const Context &ctx,
      const typename Contract::Args &args, const typename Contract::Attrs &attrs) const {
    auto kernel = provider->composition
        ? resolve_composition(*provider, [&] {
            return provider->composition->prepare(*this, ctx, args, attrs);
          })
        : prepare_selected_kernel<Contract>(provider, ctx, args, attrs);
    if (!kernel)
      throw std::runtime_error("provider returned a null plan");
    return kernel;
  }

  template <class Contract>
  void append_fixed_provider_ids(std::vector<std::string> &ids,
                                 std::optional<Device::Type> device) const {
    if (!fixed_catalogs_.size())
      return;
    fixed_catalogs_.each_provider([&](const auto &record) {
      if (record.contract_type() == std::type_index(typeid(Contract)) &&
          (!device || !record.device || device == record.device))
        ids.emplace_back(record.id);
    });
    std::sort(ids.begin(), ids.end());
  }

  template <class Contract, class F>
  static decltype(auto) resolve_composition(const ProviderHolder<Contract> &provider, F resolve) {
    auto &stack = active_compositions();
    if (std::find(stack.begin(), stack.end(), &provider) != stack.end())
      throw std::invalid_argument("composed provider dependency cycle: " + provider.value.id);
    stack.push_back(&provider);
    struct Pop {
      std::vector<const ProviderBase *> &stack;
      ~Pop() { stack.pop_back(); }
    } pop{stack};
    return resolve();
  }

  static std::vector<const ProviderBase *> &active_compositions() {
    thread_local std::vector<const ProviderBase *> stack;
    return stack;
  }

  template <class Contract>
  Support check_preparation(const ProviderHolder<Contract> &provider, const Context &context,
                            const typename Contract::Args &args,
                            const typename Contract::Attrs &attrs) const {
    auto support = provider.value.supports(context, args, attrs);
    if (!support || !provider.composition)
      return support;
    try {
      return resolve_composition(provider, [&] {
        return provider.composition->supports(*this, context, args, attrs);
      });
    } catch (const std::invalid_argument &error) {
      return Support::No(error.what());
    }
  }

  template <class Contract>
  static std::unique_ptr<Kernel<Contract>> prepare_selected_kernel(
      const std::shared_ptr<const ProviderHolder<Contract>> &selected,
      const Context &context, const typename Contract::Args &args,
      const typename Contract::Attrs &attrs) {
    auto kernel = selected->value.prepare(context, args, attrs);
    if (!kernel)
      throw std::runtime_error("provider returned a null plan");
    return kernel;
  }
  template <class Profile> Profile *checked_profile() const {
    static_assert(std::is_base_of_v<detail::RegistryProfile, Profile>);
    if (!profile_) return nullptr;
    if (auto *profile = dynamic_cast<Profile *>(profile_.get())) return profile;
    throw std::logic_error("registry profile type mismatch");
  }
  bool explicit_only(std::string_view key) const {
    return profile_ && profile_->requires_explicit_default(key);
  }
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
  lookup(const std::string &id, Device::Type device) const {
    auto it = providers_.find(id);
    if (it == providers_.end()) {
      if (const auto fixed = fixed_catalogs_.find_id(id)) {
        if (fixed->contract_type() != std::type_index(typeid(Contract)))
          throw std::invalid_argument("provider belongs to another contract");
        if (fixed->device && *fixed->device != device)
          throw std::invalid_argument("provider is registered for a different device type: " + id);
        return typed_provider<Contract>(fixed.get());
      }
      throw std::invalid_argument("unknown provider: " + id);
    }
    auto provider = typed_provider<Contract>(it->second);
    if (provider->value.device && *provider->value.device != device)
      throw std::invalid_argument("provider is registered for a different device type: " + id);
    return provider;
  }
  template <class Contract>
  static const ProviderHolder<Contract> &checked_holder(
      const ProviderBase &provider) {
    // typeid discards cv/ref qualifiers, whereas ProviderHolder<T> does not.
    static_assert(std::is_same_v<Contract, std::decay_t<Contract>>, "expected an unqualified contract");
    // Only Registry::add can populate the private provider table, and it
    // creates the final ProviderHolder<C> with this exact contract_type().
    // Preserve the checked type boundary without traversing its RTTI tree.
    if (provider.contract_type() != std::type_index(typeid(Contract)))
      throw std::invalid_argument("provider belongs to another contract");
    return static_cast<const ProviderHolder<Contract> &>(provider);
  }
  template <class Contract>
  static std::shared_ptr<const ProviderHolder<Contract>>
  typed_provider(const std::shared_ptr<const ProviderBase> &provider) {
    checked_holder<Contract>(*provider);
    return std::static_pointer_cast<const ProviderHolder<Contract>>(provider);
  }
  template <class Contract>
  std::shared_ptr<const ProviderHolder<Contract>>
  select(const Context &context, const Policy &policy) const {
    const auto device = context.device.type();
    if (!policy.provider_id.empty())
      return lookup<Contract>(policy.provider_id, device);
    const auto by_contract = device_defaults_.find(Contract::key);
    if (by_contract != device_defaults_.end()) {
      const auto by_device = by_contract->second.find(device);
      if (by_device != by_contract->second.end())
        return lookup<Contract>(by_device->second, device);
    }
    auto it = defaults_.find(Contract::key);
    if (it == defaults_.end())
      throw std::invalid_argument("no explicit default provider");
    return lookup<Contract>(it->second, device);
  }
  using DispatchKey = std::pair<std::type_index, Device::Type>;
  struct OnlineGroup {
    std::vector<std::string> ids;
    std::shared_ptr<const void> invoke;
  };
  std::map<DispatchKey, OnlineGroup> online_;
  std::map<DispatchKey, std::vector<std::string>> domains_;
  bool frozen_ = false;
  std::map<std::string, std::shared_ptr<const ProviderBase>, std::less<>>
      providers_;
  std::map<std::string, std::string, std::less<>> defaults_;
  std::map<std::string, std::map<Device::Type, std::string>, std::less<>>
      device_defaults_;
  std::unique_ptr<detail::RegistryProfile> profile_;
  std::shared_ptr<const int> cache_identity_ = std::make_shared<const int>(0);
  const std::shared_ptr<std::atomic<std::size_t>> cache_generation_ =
      std::make_shared<std::atomic<std::size_t>>(0);
  // Mutable-phase index. The providers table owns each representative.
  struct Registration {
    const ProviderBase *representative;
    std::vector<const ProviderBase *> variants;
    std::vector<std::string> standalone;
    bool is_variant(const ProviderBase *value) const {
      return std::find(variants.begin(), variants.end(), value) != variants.end();
    }
  };
  std::map<std::string, Registration, std::less<>> registration_contracts_;
  detail::FixedProviderCatalogs fixed_catalogs_;
  std::map<std::pair<std::type_index, Device::Type>, std::shared_ptr<const void>> selectors_;
};

template <auto &Catalog>
void detail::FixedProviderAccess::attach(Registry &registry) {
  attach_catalog(registry, Catalog);
}

template <std::size_t Size>
void detail::FixedProviderAccess::attach_catalog(
    Registry &registry, const FixedProviderCatalog<Size> &catalog) {
  registry.attach_fixed_catalog(catalog.view());
}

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
namespace detail {
// Hashing live arguments is an explicit policy for callers that can match
// the owning snapshot without a copy. Existing custom hashers are unchanged.
struct LivePlanCacheHash {};
} // namespace detail

// Optional worker-local pressure policy for cached_call. The owner must
// permit reconstruction of the named contract AND confirm completion of all
// its earlier submissions, including any graph users, before returning true.
// A synchronous owner can explicitly supply that guarantee. A declined
// retirement keeps the old objects and still admits the new shape.
class ScopedPlanCacheRetirement {
public:
  using Confirm = std::function<bool(std::string_view)>;
  ScopedPlanCacheRetirement(const Registry &registry, std::size_t per_site, Confirm confirm)
      : registry_(registry), limit_(per_site), confirm_(std::move(confirm)), previous_(current_) {
    if (!limit_ || !confirm_) throw std::invalid_argument("invalid plan cache retirement policy");
    current_ = this;
  }
  ScopedPlanCacheRetirement(const ScopedPlanCacheRetirement &) = delete;
  ScopedPlanCacheRetirement &operator=(const ScopedPlanCacheRetirement &) = delete;
  ~ScopedPlanCacheRetirement() {
    if (current_ != this) std::terminate();
    current_ = previous_;
  }

  template <class Store>
  static void before_miss(const Registry &registry, std::string_view contract, Store &store) {
    auto *policy = current_;
    if (!policy || &registry != &policy->registry_ || policy->busy_ ||
        store.entries.size() < policy->limit_) return;
    const auto &identity = registry.cache_identity();
    std::size_t owned = 0;
    for (const auto &item : store.entries)
      if (item.second->registry_identity == identity) ++owned;
    if (owned < policy->limit_) return;
    struct Reset {
      bool &busy;
      ~Reset() { busy = false; }
    } reset{policy->busy_};
    policy->busy_ = true;
    if (!policy->confirm_(contract)) return;
    // The callback can re-enter this site. Start iterating only after it
    // returns. Detach before invoking destructors and protect active calls.
    const auto keep = std::min(policy->limit_ / 2, store.recent.size());
    const auto end = store.recent.begin() + keep;
    std::fill(end, store.recent.end(), nullptr);
    std::vector<typename decltype(store.entries)::mapped_type> retired;
    for (auto it = store.entries.begin(); it != store.entries.end();) {
      auto *entry = it->second.get();
      if (entry->registry_identity == identity && !entry->active &&
          std::find(store.recent.begin(), end, entry) == end) {
        retired.push_back(std::move(it->second));
        it = store.entries.erase(it);
      } else ++it;
    }
  }

private:
  const Registry &registry_;
  std::size_t limit_;
  Confirm confirm_;
  ScopedPlanCacheRetirement *previous_;
  bool busy_ = false;
  inline static thread_local ScopedPlanCacheRetirement *current_ = nullptr;
};

// Multiple source interfaces may share a typed contract but expose independent
// clear operations. A cache domain supplies only its generation counter.
template <class Contract, class Key, class Prepare,
          class Hasher = PlanCacheHasher<typename Contract::Metadata, Key>,
          class Submit = StrictPlanSubmit, class CacheDomain = Contract>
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
    std::shared_ptr<const std::atomic<std::size_t>> epoch;
    Generation generation{0, 0};
    typename Contract::Metadata metadata;
    Key key;
    std::unique_ptr<Plan<Contract>> plan;
    bool active = false;
  };
  struct Store {
    std::unordered_multimap<std::size_t, std::unique_ptr<Entry>> entries;
    std::map<std::weak_ptr<const int>, Generation, std::owner_less<void>> observed_generations;
    bool deferred_cleanup = false;
    // A lookup hint into the same owning cache, not another plan/selector.
    // Compare the full live metadata before reuse; tensor addresses stay live.
    std::array<Entry *, 8> recent{};
  };
  static thread_local Store store;
  const auto current_generation = [&] {
    return Generation{registry.cache_generation(), ContractCacheEpoch<CacheDomain>::get()};
  };
  auto generation = current_generation();
  // Borrow only during this synchronous lookup. A newly retained Entry below
  // still copies the shared owner, so Registry destruction/address reuse
  // cannot alias a surviving cache entry.
  const auto &identity = registry.cache_identity();
  auto observed = store.observed_generations.find(identity);
  if (store.deferred_cleanup || observed == store.observed_generations.end() ||
      observed->second != generation) {
    // Cleanup may erase the hinted entry (including another Registry's).
    store.recent.fill(nullptr);
    for (auto it = store.observed_generations.begin(); it != store.observed_generations.end();) {
      if (it->first.expired()) it = store.observed_generations.erase(it);
      else ++it;
    }
    store.observed_generations[identity] = generation;
    std::vector<std::unique_ptr<Entry>> retired;
    bool active_stale_entry = false;
    store.deferred_cleanup = true;
    for (auto it = store.entries.begin(); it != store.entries.end();) {
      const auto &entry = *it->second;
      // A destroyed registry may still own in-flight work. Destruction
      // alone is never a drain acknowledgement. Observe explicit clears
      // across identities on this cold sweep without touching the hot path.
      if (entry.generation.registry != entry.epoch->load(std::memory_order_acquire) ||
          entry.generation.contract != generation.contract) {
        if (entry.active) {
          active_stale_entry = true;
          ++it;
        } else {
          retired.push_back(std::move(it->second));
          it = store.entries.erase(it);
        }
      } else
        ++it;
    }
    store.deferred_cleanup = active_stale_entry;
    if (!retired.empty()) {
      // A provider destructor can call back into this cache. Detach all stale
      // entries before invoking it, then use the generation after callbacks.
      retired.clear();
      generation = current_generation();
      if (store.observed_generations.at(identity) != generation)
        store.deferred_cleanup = true;
    }
  }
  Entry *entry = nullptr;
  // Handwritten contracts without a borrowed matcher keep the original single
  // metadata snapshot; probing hints must not multiply their allocations.
  if constexpr (HasBorrowedMetadataMatches<Contract>::value) {
    for (auto *recent : store.recent) {
      if (recent && recent->registry_identity == identity &&
          recent->generation == generation && recent->key == key &&
          MetadataMatches<Contract>::get(args, recent->metadata)) {
        entry = recent;
        break;
      }
    }
  }
  if (!entry) {
    constexpr bool live_lookup =
        HasBorrowedMetadataMatches<Contract>::value &&
        std::is_base_of_v<detail::LivePlanCacheHash, Hasher>;
    const auto find_entry = [&](std::size_t hash, const auto &matches) -> Entry * {
      const auto bucket = store.entries.equal_range(hash);
      for (auto it = bucket.first; it != bucket.second; ++it) {
        auto &candidate = *it->second;
        if (candidate.registry_identity == identity &&
            candidate.generation == generation && matches(candidate.metadata) &&
            candidate.key == key)
          return &candidate;
      }
      return nullptr;
    };
    const auto prepare_and_store = [&](std::size_t hash,
                                       const typename Contract::Metadata &metadata) -> Entry * {
      ScopedPlanCacheRetirement::before_miss(registry, Contract::key, store);
      auto prepared = prepare();
      // Preparation can invalidate the cache or recursively publish this key.
      // This invocation keeps its own plan, but must not cache an entry that
      // is already obsolete or replace the recursive call's published plan.
      if (current_generation() != generation ||
          find_entry(hash, [&](const auto &stored) { return stored == metadata; })) {
        submit(prepared, ctx, args);
        return nullptr;
      }
      auto created = std::make_unique<Entry>(
          Entry{identity, registry.cache_epoch(), generation, metadata, key,
                std::make_unique<Plan<Contract>>(std::move(prepared)), false});
      auto *result = created.get();
      store.entries.emplace(hash, std::move(created));
      return result;
    };
    if constexpr (live_lookup) {
      // The live hash must agree with the owning metadata hash. All fields
      // are compared on a hit, and only a miss takes a new owning snapshot.
      const auto hash = hasher.hash_args(args, key);
      entry = find_entry(hash, [&](const auto &stored) {
        return MetadataMatches<Contract>::get(args, stored);
      });
      if (!entry)
        entry = prepare_and_store(hash, Contract::metadata(args));
    } else {
      const auto metadata = Contract::metadata(args);
      const auto hash = hasher(metadata, key);
      entry = find_entry(hash, [&](const auto &stored) { return stored == metadata; });
      if (!entry)
        entry = prepare_and_store(hash, metadata);
    }
    if (!entry)
      return;
  }
  // Keep a small working set of hints for alternating shapes (e.g. GEMM's
  // projection/down-projection). All remaining shapes stay in entries.
  if constexpr (HasBorrowedMetadataMatches<Contract>::value) {
    auto hint = std::find(store.recent.begin(), store.recent.end(), entry);
    if (hint == store.recent.end())
      --hint;
    std::move_backward(store.recent.begin(), hint, hint + 1);
    store.recent.front() = entry;
  }
  if (entry && entry->active) {
    auto nested = prepare();
    submit(nested, ctx, args);
    return;
  }
  // A retry can call back into this cache while preparing an empty entry.
  // Keep its storage alive through preparation, execution, and failure cleanup.
  struct ActiveEntry {
    Entry &entry;
    explicit ActiveEntry(Entry &value) : entry(value) { entry.active = true; }
    ~ActiveEntry() { entry.active = false; }
  } active(*entry);
  if (!entry->plan) {
    entry->plan = std::make_unique<Plan<Contract>>(prepare());
  }
  try {
    submit(*entry->plan, ctx, args);
  } catch (...) {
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
#define INFINIOPS_SOURCE_ENTRY(symbol, statement)                              \
  namespace infini::ops::sdk {                                                 \
  void symbol(Registry &registry) { statement; }                                \
  }

// The role selects the registration policy. Groups publish coordinated typed views.
#define INFINIOPS_IMPLEMENTATION(role, impl) INFINIOPS_DETAIL_##role(impl)
#define INFINIOPS_DETAIL_GROUP(impl) \
  INFINIOPS_SOURCE_ENTRY(register_##impl, ::impl::publish(registry))
