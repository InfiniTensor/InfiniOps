#pragma once
#include <infini/ops/runtime.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <typeindex>
#include <utility>

namespace infini::ops::sdk {

template <class Contract> class Kernel {
public:
  virtual ~Kernel() = default;
  virtual std::size_t workspace_size_in_bytes() const { return 0; }
  virtual bool capture_safe() const { return false; }
  virtual void execute(const Context &, const typename Contract::Args &,
                       const typename Contract::Attrs &) = 0;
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

template <class Contract> class Plan {
public:
  Plan(Plan &&) = default;
  Plan &operator=(Plan &&) = default;
  Plan(const Plan &) = delete;
  Plan &operator=(const Plan &) = delete;
  const std::string &provider_id() const { return provider_->value.id; }
  std::size_t workspace_size_in_bytes() const {
    return kernel_->workspace_size_in_bytes();
  }
  bool capture_safe() const { return kernel_->capture_safe(); }
  // Plans are non-reentrant. Bindings can change addresses, not metadata.
  // Direct execution never acquires transient workspace (graph owner supplies
  // it).
  void run(const Context &context, const typename Contract::Args &args) {
    auto valid = Contract::validate(context, args, attrs_, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (Contract::metadata(args) != metadata_)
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
       std::unique_ptr<Kernel<Contract>> kernel,
       const typename Contract::Args &args,
       const typename Contract::Attrs &attrs)
      : provider_(std::move(provider)), kernel_(std::move(kernel)),
        metadata_(Contract::metadata(args)), attrs_(attrs) {}
  std::shared_ptr<const ProviderHolder<Contract>> provider_;
  std::unique_ptr<Kernel<Contract>> kernel_;
  typename Contract::Metadata metadata_;
  typename Contract::Attrs attrs_;
};

class Registry {
public:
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
    return Plan<Contract>(std::move(provider), std::move(kernel), args, attrs);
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
};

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
