#pragma once

#include <infini/ops/compat/provider.h>

namespace infini::ops::compat {
namespace fixed_import {
struct Entry {
  sdk::detail::FixedProviderDescriptor provider;
  fixed_routes::Route route;
};

template <class PhysicalId, class Contract> constexpr auto provider_id() {
  constexpr std::string_view physical_id = PhysicalId::value;
  constexpr std::string_view hash = Contract::hash;
  std::array<char, physical_id.size() + 1 + hash.size()> result{};
  std::size_t position = 0;
  for (const char character : physical_id)
    result[position++] = character;
  result[position++] = ':';
  for (const char character : hash)
    result[position++] = character;
  return result;
}

template <class Key, class Concrete, class Contract, Device::Type DeviceType,
          std::size_t Slot>
sdk::Provider<Contract> bind(
    const sdk::detail::FixedProviderDescriptor &description) {
  return make_imported_provider<Key, Concrete, Contract, true>(
      std::string(description.id), DeviceType, Slot,
      pinned_import_qualification<Concrete, Contract>());
}

template <class Key, class Concrete, class Contract, class PhysicalId,
          Device::Type DeviceType, std::size_t Slot>
struct RouteRecipe {
  inline static constexpr auto id = provider_id<PhysicalId, Contract>();
  inline static constexpr std::string_view id_view{id.data(), id.size()};
  inline static constexpr Entry value{
      // Imported descriptors qualify through supports. The legacy slot carries
      // the device; a declared provider device would change public enumeration.
      sdk::detail::FixedProviderDescriptor::describe<
          Contract, bind<Key, Concrete, Contract, DeviceType, Slot>>(id_view),
      {Contract::key, Contract::operator_name, id_view, DeviceType, Slot}};
};

template <class Key, class Concrete, class Contract, class PhysicalId,
          Device::Type DeviceType, std::size_t Slot>
constexpr auto describe_overload() {
  if constexpr (ConfigConstructor<Concrete, typename Contract::Args>::with_config ||
                ConfigConstructor<Concrete, typename Contract::Args>::plain) {
    return std::tuple{RouteRecipe<Key, Concrete, Contract, PhysicalId, DeviceType, Slot>::value};
  } else {
    return std::tuple<>{};
  }
}

template <const char *Id, class Key, class Concrete, Device::Type DeviceType,
          std::size_t Slot>
struct PinnedOperator {
  struct PhysicalId {
    inline static constexpr std::string_view value = Id;
  };

  static constexpr auto entries() {
    return Binding<Key>::template fixed_pinned_routes<
        Concrete, PhysicalId, DeviceType, Slot>();
  }
  static void add(sdk::Registry &registry) {
    Binding<Key>::template add<Concrete>(registry, Id, DeviceType, Slot,
                                        legacy_interface_only);
  }
};

template <const char *Id, class Key, class Concrete, Device::Type DeviceType,
          std::size_t Slot, class... Contracts>
struct PinnedOverloads {
  struct PhysicalId {
    inline static constexpr std::string_view value = Id;
  };

  static constexpr auto entries() {
    return std::tuple_cat(
        describe_overload<Key, Concrete, Contracts, PhysicalId, DeviceType, Slot>()...);
  }
  template <class Qualification = LegacyInterfaceOnly>
  static void add(sdk::Registry &registry, Qualification qualification = {}) {
    (add_overload<Key, Concrete, Contracts>(registry, Contracts::operator_name,
                                          Id, DeviceType, Slot, qualification),
     ...);
  }
};

template <class... Operators> struct PinnedGroup {
  static constexpr auto entries() {
    return std::tuple_cat(Operators::entries()...);
  }
  static void add(sdk::Registry &registry) {
    (Operators::add(registry), ...);
  }
};

template <class Recipe> struct Assembly {
  inline static constexpr auto entries = Recipe::entries();
  inline static constexpr auto providers = std::apply(
      [](const auto &...entry) {
        return sdk::detail::FixedProviderCatalog(
            std::array<sdk::detail::FixedProviderDescriptor, sizeof...(entry)>{entry.provider...});
      },
      entries);
  inline static constexpr auto routes = std::apply(
      [](const auto &...entry) {
        return fixed_routes::Catalog(
            std::array<fixed_routes::Route, sizeof...(entry)>{entry.route...});
      },
      entries);

  static void attach(sdk::Registry &registry) {
    sdk::detail::FixedProviderAccess::attach<providers>(registry);
    LegacyRegistry::attach_fixed_routes<routes>(registry);
  }
};
} // namespace fixed_import
} // namespace infini::ops::compat
