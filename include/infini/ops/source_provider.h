#pragma once
#include <infini/ops/provider_sdk.h>
#include <type_traits>

namespace infini::ops::sdk {

namespace source {
// A leaf with address-dependent eligibility may opt in without changing its ID or role.
struct BindingLimited {};

template <class Impl, class C = typename Impl::Contract>
Provider<C> make_provider(std::string_view id) {
  Provider<C> provider{
      std::string(id), C::hash, Impl::supports,
      [](const Context &ctx, const typename C::Args &args, const typename C::Attrs &attrs) {
        if constexpr (std::is_constructible_v<Impl, const Context &, const typename C::Args &,
                                              const typename C::Attrs &>)
          return std::make_unique<Impl>(ctx, args, attrs);
        else
          return std::make_unique<Impl>();
      }};
  if constexpr (std::is_base_of_v<BindingLimited, Impl>)
    return Registry::limit_bindings(std::move(provider));
  return provider;
}

template <class C>
void check_contract(std::string_view key, std::string_view hash) {
  if (key != C::key || hash != C::hash)
    throw std::invalid_argument("source provider does not match its declared contract");
}

template <class C>
void install(Registry &registry, Provider<C> provider,
             std::string_view key, std::string_view hash, Device::Type device,
             bool primary) {
  check_contract<C>(key, hash);
  if (provider.device && *provider.device != device)
    throw std::invalid_argument("source provider device mismatch");
  provider.device = device;
  if (primary)
    registry.add_primary(std::move(provider));
  else
    registry.add_variant(std::move(provider));
}

// Standalone domain admission must be declared by the implementation.
// Existing extensions never acquire a default simply by being linked.
template<class Impl, class = void> struct Domain {
  static constexpr DomainRole role = DomainRole::Extension;
};
template<class Impl> struct Domain<Impl, std::void_t<decltype(Impl::domain_role)>> {
  static constexpr DomainRole role = Impl::domain_role;
};

// A stable tuning ID is optional. The build supplies a deterministic default.
template<class Impl>
auto identity(std::string_view, int) -> decltype(Impl::provider_id()) {
  return Impl::provider_id();
}
template<class Impl>
std::string_view identity(std::string_view generated, long) { return generated; }

} // namespace source
} // namespace infini::ops::sdk

#define INFINIOPS_LEAF_ENTRY(anchor, impl, primary)                           \
  namespace infini::ops::sdk {                                              \
  void register_##anchor(Registry &registry, std::string_view key,           \
                         std::string_view hash, Device::Type device) {       \
    auto id = source::identity<impl>(INFINIOPS_LEAF_ID, 0);                 \
    source::install(registry, source::make_provider<impl>(id), key, hash,    \
                    device, primary);                                       \
  }                                                                         \
  }
#define INFINIOPS_AUTO_FACTORY(anchor, impl, primary) \
  INFINIOPS_LEAF_ENTRY(anchor, impl, primary)
#define INFINIOPS_DETAIL_PRIMARY(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, true)
#define INFINIOPS_DETAIL_VARIANT(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, false)

// A native domain implementation may extend a default's input range.
// It cannot replace a pinned provider or recover from an execution error.
#define INFINIOPS_DOMAIN_ENTRY(anchor, impl)                                \
  namespace infini::ops::sdk {                                              \
  void register_##anchor(Registry &registry, std::string_view key,           \
                         std::string_view hash, Device::Type device) {       \
    source::check_contract<typename impl::Contract>(key, hash);              \
    auto provider = source::make_provider<impl>(INFINIOPS_LEAF_ID);          \
    provider.device = device;                                               \
    registry.add_domain(std::move(provider), source::Domain<impl>::role);    \
  }                                                                         \
  }
#define INFINIOPS_AUTO_DOMAIN(anchor, impl) INFINIOPS_DOMAIN_ENTRY(anchor, impl)
#define INFINIOPS_DETAIL_DOMAIN(impl) INFINIOPS_AUTO_DOMAIN(INFINIOPS_LEAF_ANCHOR, impl)
