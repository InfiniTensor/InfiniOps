#pragma once
#include <infini/ops/provider_sdk.h>
#include <type_traits>

// A single-contract source exports one factory. The assembly supplies the
// contract and device from the selected package, never from the source name.
namespace infini::ops::sdk::source {

// Implement execute() and supply a stable id. Narrow implementations override
// supports(). A metadata constructor is optional, never retain call addresses.
template <class C, class Derived>
struct Implementation : Kernel<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support supports(const Context &, const Args &, const Attrs &) {
    return Support::Yes();
  }

  static Provider<C> provider() {
    return {std::string(Derived::id), C::hash, Derived::supports,
            [](const Context &ctx, const Args &args, const Attrs &attrs) {
              if constexpr (std::is_constructible_v<Derived, const Context &, const Args &, const Attrs &>)
                return std::make_unique<Derived>(ctx, args, attrs);
              else
                return std::make_unique<Derived>();
            }};
  }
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
} // namespace infini::ops::sdk::source

#define INFINIOPS_SOURCE_FACTORY(name, factory, primary)                     \
  namespace infini::ops::sdk {                                              \
  void register_##name(Registry &registry,                                   \
                       std::string_view key, std::string_view hash,          \
                       Device::Type device) {                               \
    source::install(registry, factory(), key, hash, device, primary);        \
  }                                                                         \
  }
#define INFINIOPS_REGISTER_PROVIDER_PRIMARY(name, factory) \
  INFINIOPS_SOURCE_FACTORY(name, factory, true)
#define INFINIOPS_REGISTER_PROVIDER_VARIANT(name, factory) \
  INFINIOPS_SOURCE_FACTORY(name, factory, false)
