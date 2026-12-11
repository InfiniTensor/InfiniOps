#pragma once
#include <infini/ops/compat/provider.h>

namespace infini::ops::compat {
// Provider packages may explicitly supply a strict concrete type when a
// published contract and a frozen legacy edge case differ. Registration,
// selection and lifetime management stay on the shared route.
template <class Concrete, class Contract>
struct CanonicalNativeType {
  using type = Concrete;
};

template <class Concrete, class Mapping>
using CanonicalNative = typename CanonicalNativeType<Concrete, typename Mapping::Contract>::type;

template <class Mapping, class Attrs>
auto canonical_native_config(int, const Attrs &attrs)
    -> decltype(Mapping::config(attrs)) {
  return Mapping::config(attrs);
}

template <class Mapping, class Attrs>
Config canonical_native_config(long, const Attrs &) {
  return {};
}

// A typed view of the same physical native implementation. The generated
// mapping owns argument adaptation; this adapter owns exactly one Concrete.
// It calls no legacy Call/Make, and uses the ordinary strict Registry/Plan
// path.
template <class Key, class Concrete, class Mapping>
class CanonicalNativeKernel final
    : public sdk::Kernel<typename Mapping::Contract> {
public:
  using Contract = typename Mapping::Contract;
  using Invocation = typename Mapping::Invocation;
  CanonicalNativeKernel(const Context &context,
                        const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs,
                        std::size_t slot) {
    const auto values = Mapping::arguments(args, attrs);
    const auto config = canonical_native_config<Mapping>(0, attrs);
    std::apply(
        [&](const auto &...parameters) {
          if constexpr (ConfigConstructor<Concrete,
                            typename Invocation::Args>::with_config)
            kernel_.emplace(config, parameters...);
          else
            kernel_.emplace(parameters...);
        },
        values);
    kernel_->initialize_config(config, slot);
    kernel_->bind_imported_context(context);
  }
  // Registry owns this wrapper at a stable heap address. Construct the native
  // instance in place; moving a Plan transfers only its owning Kernel pointer.
  CanonicalNativeKernel(const CanonicalNativeKernel &) = delete;
  CanonicalNativeKernel &operator=(const CanonicalNativeKernel &) = delete;
  CanonicalNativeKernel(CanonicalNativeKernel &&) = delete;
  CanonicalNativeKernel &operator=(CanonicalNativeKernel &&) = delete;
  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }
  bool capture_safe() const override { return kernel_->capture_safe(); }
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    kernel_->bind_imported_context(context);
    const auto values = Mapping::arguments(args, attrs);
    execute_native<Key, Concrete, Invocation, true>(*kernel_, values);
  }

private:
  std::optional<Concrete> kernel_;
};

// Ordinary/unqualified legacy additions do not acquire a new semantic view.
// A provider may implement the canonical contract directly through
// sdk::Provider.
template <class Key, class Concrete, class Mapping, bool CheckNativeSupport = false,
          class... Qualifications>
void add_canonical_native_view(sdk::Registry &, const std::string &,
                               Device::Type, std::size_t, Qualifications...) {}

// One physical provider can implement only a subset of a legacy class's
// overloads. A view is registered only for a constructor that it supplies.
template <class Key, class Concrete, class Mapping, bool CheckNativeSupport = false,
          std::enable_if_t<ConfigConstructor<CanonicalNative<Concrete, Mapping>,
              typename Mapping::Invocation::Args>::plain ||
              ConfigConstructor<CanonicalNative<Concrete, Mapping>,
              typename Mapping::Invocation::Args>::with_config, int> = 0>
void add_canonical_native_view(sdk::Registry &registry,
                               const std::string &physical_id,
                               Device::Type device, std::size_t slot,
                               LegacyInterfaceOnly) {
  using Contract = typename Mapping::Contract;
  using Native = CanonicalNative<Concrete, Mapping>;
  const auto id = physical_id + ":" + Contract::hash;
  sdk::Provider<Contract> provider;
  provider.id = id;
  provider.contract_hash = Contract::hash;
  provider.device = device;
  provider.supports = [device](const Context &context, const auto &args,
                               const auto &attrs) {
    if (context.device.type() != device)
      return Support::No("wrong provider device");
    // Registry::can_prepare/prepare and strict Plan::run have already run the
    // complete public Contract validation before reaching this private view.
    // It has no legacy route or execution facet. Keep only the native domain
    // query here; it must still run for every live Context/argument binding.
    auto support = Mapping::supports(context, args, attrs);
    if constexpr (CheckNativeSupport) {
      if (support) {
        const auto config = canonical_native_config<Mapping>(0, attrs);
        return std::apply(
            [&config](const auto &...values) {
              return imported_supports_config<Native>(0, config, values...);
            }, Mapping::arguments(args, attrs));
      }
    }
    return support;
  };
  provider.prepare = [slot](const Context &context, const auto &args,
                            const auto &attrs) {
    return std::make_unique<CanonicalNativeKernel<Key, Native, Mapping>>(
        context, args, attrs, slot);
  };
  registry.add<Contract>(std::move(provider));
  if (slot == Mapping::default_implementation_index)
    registry.template set_default<Contract>(device, id);
}
} // namespace infini::ops::compat
