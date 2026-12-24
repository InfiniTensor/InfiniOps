#pragma once
#include <infini/ops/provider_sdk.h>
#include <type_traits>

namespace infini::ops::sdk {

namespace source {
template <class Impl, class C = typename Impl::Contract>
Provider<C> make_provider(std::string_view id) {
  return {std::string(id), C::hash, Impl::supports,
          [](const Context &ctx, const typename C::Args &args, const typename C::Attrs &attrs) {
            if constexpr (std::is_constructible_v<Impl, const Context &, const typename C::Args &,
                                                  const typename C::Attrs &>)
              return std::make_unique<Impl>(ctx, args, attrs);
            else
              return std::make_unique<Impl>();
          }};
}

// Fixed catalogs use the same construction and qualification defaults while
// keeping their published identifiers and lazy registry binding.
template <class Impl>
Provider<typename Impl::Contract> bind_fixed(const detail::FixedProviderDescriptor &record) {
  auto provider = make_provider<Impl>(record.id);
  provider.device = record.device;
  return provider;
}

// Keep explicitly named source packages source-compatible.
template <class C, class Derived>
struct Implementation : sdk::Implementation<C> {
  static Provider<C> provider() { return make_provider<Derived, C>(std::string(Derived::id)); }
};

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

// A migrated single implementation can have a published ID and either
// a lazy catalog binding or an explicit per-device default. Only packages
// listed in the tree's compatibility manifest supply one of these records.
struct Fixed {
  std::string_view id;
  Device::Type device;
};
struct DeviceDefault {
  std::string_view id;
  Device::Type device;
  std::string_view suffix{};
};

template <class Impl>
inline constexpr detail::FixedProviderCatalog fixed_catalog{std::array{
    detail::FixedProviderDescriptor::describe<typename Impl::Contract, bind_fixed<Impl>>(
        Impl::registration.id, Impl::registration.device)}};

template <class Impl, bool Primary, class Registration>
void install_leaf(Registry &registry, std::string_view key, std::string_view hash,
                  Device::Type device, Registration record) {
  using C = typename Impl::Contract;
  if constexpr (std::is_same_v<Registration, std::string_view>) {
    install(registry, make_provider<Impl>(record), key, hash, device, Primary);
  } else {
    static_assert(Primary, "a published package cannot become a variant");
    check_contract<C>(key, hash);
    if (record.device != device)
      throw std::invalid_argument("source provider device mismatch");
    if constexpr (std::is_same_v<Registration, Fixed>) {
      registry.add(detail::LinkedProvider::from<fixed_catalog<Impl>>());
    } else {
      static_assert(std::is_same_v<Registration, DeviceDefault>);
      std::string id(record.id);
      if (!record.suffix.empty()) id.append(record.suffix);
      auto provider = make_provider<Impl>(id);
      provider.device = device;
      registry.add(std::move(provider));
      registry.set_default<C>(device, std::move(id));
    }
  }
}
} // namespace source
} // namespace infini::ops::sdk

#define INFINIOPS_SOURCE_DESCRIPTOR(name, descriptor, primary)                     \
  namespace infini::ops::sdk {                                              \
  void register_##name(Registry &registry,                                   \
                       std::string_view key, std::string_view hash,          \
                       Device::Type device) {                               \
    source::install(registry, descriptor, key, hash, device, primary);        \
  }                                                                         \
  }
#define INFINIOPS_SOURCE_FACTORY(name, factory, primary) \
  INFINIOPS_SOURCE_DESCRIPTOR(name, factory(), primary)
#define INFINIOPS_REGISTER_PROVIDER_PRIMARY(name, factory) \
  INFINIOPS_SOURCE_FACTORY(name, factory, true)
#define INFINIOPS_REGISTER_PROVIDER_VARIANT(name, factory) \
  INFINIOPS_SOURCE_FACTORY(name, factory, false)

// Only the tree can opt a file into published identity and policy.
#ifdef INFINIOPS_PRESERVED_LEAF
#define INFINIOPS_LEAF_REGISTRATION(impl) impl::registration
#else
#define INFINIOPS_LEAF_REGISTRATION(impl) std::string_view(INFINIOPS_LEAF_ID)
#endif
#define INFINIOPS_LEAF_ENTRY(anchor, impl, primary)                           \
  namespace infini::ops::sdk {                                              \
  void register_##anchor(Registry &registry, std::string_view key,           \
                         std::string_view hash, Device::Type device) {       \
    source::install_leaf<impl, primary>(registry, key, hash, device,         \
                                        INFINIOPS_LEAF_REGISTRATION(impl));  \
  }                                                                         \
  }
#define INFINIOPS_AUTO_FACTORY(anchor, impl, primary) \
  INFINIOPS_LEAF_ENTRY(anchor, impl, primary)
#define INFINIOPS_REGISTER_IMPL_PRIMARY(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, true)
#define INFINIOPS_REGISTER_IMPL_VARIANT(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, false)
