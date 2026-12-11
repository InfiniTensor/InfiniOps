#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeindex>
#include <utility>
#include <vector>

#include <infini/ops/runtime.h>

namespace infini::ops::sdk {
class Registry;
struct ProviderBase;
template <class Contract> struct ProviderHolder;

namespace detail {

// Linked, immutable recipes use process-lifetime descriptors. The builder
// binds callbacks; it must not query the Registry or initialize a backend.
// Runtime-supplied providers still use Registry::add and own their data.
class FixedProviderDescriptor {
public:
  template <class Contract, auto Bind>
  static constexpr FixedProviderDescriptor
  describe(std::string_view id, std::optional<Device::Type> device = {}) {
    return {
        id, Contract::key, Contract::hash, device,
        [] { return std::type_index(typeid(Contract)); },
        [](const FixedProviderDescriptor &description)
            -> std::shared_ptr<const ProviderBase> {
          auto provider = Bind(description);
          if (provider.id != description.id ||
              provider.contract_hash != description.contract_hash ||
              provider.device != description.device || !provider.supports ||
              !provider.prepare)
            throw std::logic_error("fixed provider binding differs from its descriptor");
          return std::make_shared<ProviderHolder<Contract>>(std::move(provider));
        }};
  }

  const std::string_view id;
  const std::string_view contract_key;
  const std::string_view contract_hash;
  const std::optional<Device::Type> device;

  std::type_index contract_type() const { return type_(); }

private:
  friend class FixedProviderBinding;
  using Type = std::type_index (*)();
  using Bind = std::shared_ptr<const ProviderBase> (*)(const FixedProviderDescriptor &);

  constexpr FixedProviderDescriptor(std::string_view id, std::string_view key,
                                    std::string_view hash,
                                    std::optional<Device::Type> device,
                                    Type type, Bind bind)
      : id(id), contract_key(key), contract_hash(hash), device(device),
        type_(type), bind_(bind) {}

  Type type_;
  Bind bind_;
};

struct FixedProviderCatalogView {
  const FixedProviderDescriptor *descriptors = nullptr;
  const std::size_t *by_id = nullptr;
  const std::size_t *by_contract = nullptr;
  std::size_t size = 0;

  const FixedProviderDescriptor *find_id(std::string_view id) const {
    return find<&FixedProviderDescriptor::id>(by_id, id);
  }

  const FixedProviderDescriptor *find_contract(std::string_view key) const {
    return find<&FixedProviderDescriptor::contract_key>(by_contract, key);
  }

private:
  template <auto Field>
  const FixedProviderDescriptor *find(const std::size_t *index,
                                      std::string_view value) const {
    if (!size)
      return nullptr;
    const auto end = index + size;
    const auto found = std::lower_bound(
        index, end, value, [&](std::size_t i, std::string_view key) {
          return descriptors[i].*Field < key;
        });
    return found != end && descriptors[*found].*Field == value
               ? &descriptors[*found]
               : nullptr;
  }
};

template <std::size_t Size> class FixedProviderCatalog {
public:
  constexpr explicit FixedProviderCatalog(
      std::array<FixedProviderDescriptor, Size> descriptors)
      : descriptors_(descriptors),
        by_id_(order<&FixedProviderDescriptor::id>(descriptors)),
        by_contract_(order<&FixedProviderDescriptor::contract_key>(descriptors)) {}

  constexpr FixedProviderCatalogView view() const {
    return {descriptors_.data(), by_id_.data(), by_contract_.data(), Size};
  }

private:
  template <auto Field>
  static constexpr std::array<std::size_t, Size>
  order(const std::array<FixedProviderDescriptor, Size> &descriptors) {
    std::array<std::size_t, Size> result{};
    for (std::size_t i = 0; i < Size; ++i) {
      std::size_t position = i;
      while (position > 0 &&
             descriptors[i].*Field < descriptors[result[position - 1]].*Field) {
        result[position] = result[position - 1];
        --position;
      }
      result[position] = i;
    }
    return result;
  }

  std::array<FixedProviderDescriptor, Size> descriptors_;
  std::array<std::size_t, Size> by_id_;
  std::array<std::size_t, Size> by_contract_;
};

class FixedProviderBinding {
public:
  const std::shared_ptr<const ProviderBase> &
  get(const FixedProviderDescriptor &descriptor) const {
    if (!ready_.load(std::memory_order_acquire)) {
      if (binding_)
        throw std::logic_error("fixed provider binding must not resolve another provider");
      const std::lock_guard<std::mutex> lock(initialize_);
      if (!ready_.load(std::memory_order_relaxed)) {
        struct BindingScope {
          BindingScope() { binding_ = true; }
          ~BindingScope() { binding_ = false; }
        } scope;
        owner_ = descriptor.bind_(descriptor);
        ready_.store(true, std::memory_order_release);
      }
    }
    return owner_;
  }

private:
  mutable std::mutex initialize_;
  mutable std::atomic<bool> ready_{false};
  mutable std::shared_ptr<const ProviderBase> owner_;
  inline static thread_local bool binding_ = false;
};

struct FixedProviderReference {
  const FixedProviderDescriptor *descriptor = nullptr;
  const FixedProviderBinding *binding = nullptr;

  explicit operator bool() const { return descriptor != nullptr; }
  const FixedProviderDescriptor *operator->() const { return descriptor; }
  const std::shared_ptr<const ProviderBase> &get() const {
    return binding->get(*descriptor);
  }
};

class FixedProviderCatalogs {
  struct Catalog {
    FixedProviderCatalogView view;
    std::unique_ptr<FixedProviderBinding[]> bindings;
  };

public:
  FixedProviderReference find_id(std::string_view id) const {
    for (const auto &catalog : catalogs_) {
      if (const auto *found = catalog.view.find_id(id))
        return {found, &catalog.bindings[found - catalog.view.descriptors]};
    }
    return {};
  }

  const FixedProviderDescriptor *find_contract(std::string_view key) const {
    for (const auto &catalog : catalogs_)
      if (const auto *found = catalog.view.find_contract(key))
        return found;
    return nullptr;
  }

  template <class Visit> void each_provider(Visit visit) const {
    for (const auto &catalog : catalogs_)
      for (std::size_t i = 0; i < catalog.view.size; ++i)
        visit(catalog.view.descriptors[i]);
  }

  template <class Visit> void each_contract(Visit visit) const {
    for (const auto &catalog : catalogs_) {
      const auto &view = catalog.view;
      for (std::size_t i = 0; i < view.size; ++i) {
        const auto key = view.descriptors[view.by_contract[i]].contract_key;
        if (!i || key != view.descriptors[view.by_contract[i - 1]].contract_key)
          visit(key);
      }
    }
  }

  void append(FixedProviderCatalogView view) {
    if (!view.size)
      return;
    auto bindings = std::make_unique<FixedProviderBinding[]>(view.size);
    catalogs_.push_back({view, std::move(bindings)});
    size_ += view.size;
  }

  std::size_t size() const { return size_; }

private:
  std::vector<Catalog> catalogs_;
  std::size_t size_ = 0;
};

struct FixedProviderAccess {
  // A reference template argument prevents attaching a temporary or local
  // recipe to a Registry whose plans and callbacks can outlive that caller.
  template <auto &Catalog> static void attach(Registry &registry);

private:
  template <std::size_t Size>
  static void attach_catalog(Registry &registry,
                             const FixedProviderCatalog<Size> &catalog);
};

class LinkedProvider {
public:
  template <auto &Catalog> static constexpr LinkedProvider from() {
    static_assert(Catalog.view().size == 1,
                  "a linked provider must describe exactly one implementation");
    return LinkedProvider(&FixedProviderAccess::attach<Catalog>);
  }

private:
  friend class ::infini::ops::sdk::Registry;
  using Attach = void (*)(Registry &);
  constexpr explicit LinkedProvider(Attach attach) : attach_(attach) {}
  Attach attach_;
};

} // namespace detail
} // namespace infini::ops::sdk
