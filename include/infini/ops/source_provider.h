#pragma once
#include <infini/ops/provider_sdk.h>
#include <type_traits>

namespace infini::ops::sdk {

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

// Keep explicitly named source packages source-compatible.
template <class C, class Derived>
struct Implementation : sdk::Implementation<C> {
  static Provider<C> provider() { return make_provider<Derived, C>(std::string(Derived::id)); }
};

template <class C>
void install(Registry &registry, Provider<C> provider,
             std::string_view key, std::string_view hash, Device::Type device,
             bool primary) {
  if (key != C::key || hash != C::hash)
    throw std::invalid_argument("source provider does not match its declared contract");
  if (provider.device && *provider.device != device)
    throw std::invalid_argument("source provider device mismatch");
  provider.device = device;
  if (primary)
    registry.add_primary(std::move(provider));
  else
    registry.add_variant(std::move(provider));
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

// The tree supplies a path-stable ID and a link anchor per source file.
#define INFINIOPS_AUTO_FACTORY(anchor, impl, primary) \
  INFINIOPS_SOURCE_DESCRIPTOR(anchor, source::make_provider<impl>(INFINIOPS_LEAF_ID), primary)
#define INFINIOPS_REGISTER_IMPL_PRIMARY(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, true)
#define INFINIOPS_REGISTER_IMPL_VARIANT(impl) \
  INFINIOPS_AUTO_FACTORY(INFINIOPS_LEAF_ANCHOR, impl, false)
