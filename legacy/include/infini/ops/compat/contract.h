#pragma once
#include <cmath>
#include <cstring>
#include <infini/ops/compat/operator.h>
#include <infini/ops/compat/registry.h>
#include <new>

namespace infini::ops::compat {
template <class Contract> struct ContractTag {
  using type = Contract;
};
template <class Key> struct ExecutionFamily;
struct ConfigurationKey {
  bool known = false;
  // The four frozen Config types need at most 21 bytes. Keep hot Call keys
  // on the stack rather than introducing repeated vector growth allocations.
  std::array<unsigned char, 32> bytes{};
  std::size_t size = 0;
  template <class T> void append(const T &value) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (size > bytes.size() || sizeof(T) > bytes.size() - size)
      throw std::length_error(
          "compatibility configuration key exceeds its declared capacity");
    std::memcpy(bytes.data() + size, &value, sizeof(T));
    size += sizeof(T);
  }
  bool operator==(const ConfigurationKey &other) const {
    return known == other.known && size == other.size &&
           std::equal(bytes.begin(), bytes.begin() + size, other.bytes.begin());
  }
  std::size_t cache_hash() const {
    auto seed = std::size_t(known);
    for (std::size_t i = 0; i < size; ++i)
      sdk::cache_hash_combine(seed, bytes[i]);
    return seed;
  }
};
// Defined from the selected fixed declaration catalog, after typed Config
// classes are visible. Unknown derived configs deliberately bypass caching.
inline ConfigurationKey configuration_key(const Config &config);
// Exact frozen types only: never invoke virtual Clone or slice derived types.
inline std::shared_ptr<const Config>
configuration_snapshot(const Config &config);
// The old float hash equates signed zero. These finite typed-config fields
// retain that rule. Declared bitwise scalar keys keep their raw bits.
inline float legacy_config_float(float value) {
  return value == 0 ? 0.f : value;
}
template <class Key>
ConfigurationKey legacy_configuration_key(const Config &config);
template <class Contract>
void append_legacy_argument_key(ConfigurationKey &,
                                const typename Contract::Args &) {}
template <class T> struct Snapshot {
  using Type = T;
  static Type take(const T &value) { return value; }
  static bool matches(const T &value, const Type &stored) {
    return value == stored;
  }
};
template <class T> struct FloatingSnapshot {
  T value;
  std::size_t cache_hash() const { return std::hash<T>{}(value); }
  bool operator==(const FloatingSnapshot &other) const {
    return value == other.value ||
           (std::isnan(value) && std::isnan(other.value) &&
            std::memcmp(&value, &other.value, sizeof(T)) == 0);
  }
};
template <> struct Snapshot<float> {
  using Type = FloatingSnapshot<float>;
  static Type take(float value) { return {value}; }
  static bool matches(float value, const Type &stored) {
    return Type{value} == stored;
  }
};
template <> struct Snapshot<double> {
  using Type = FloatingSnapshot<double>;
  static Type take(double value) { return {value}; }
  static bool matches(double value, const Type &stored) {
    return Type{value} == stored;
  }
};
// Compatibility-only owning metadata. The fixed RT keeps common ranks inline
// and owns its overflow storage; retaining its public view avoids two vector
// allocations per tensor without keeping the caller's address or metadata.
class TensorSnapshot {
public:
  explicit TensorSnapshot(const Tensor &value)
      : value_(nullptr, value.shape(), value.dtype(), value.device(),
               value.strides()) {}
  TensorSnapshot(const TensorSnapshot &) = default;
  TensorSnapshot(TensorSnapshot &&) noexcept = default;
  TensorSnapshot &operator=(const TensorSnapshot &other) {
    if (this != &other) {
      Tensor replacement(other.value_);
      replace(std::move(replacement));
    }
    return *this;
  }
  TensorSnapshot &operator=(TensorSnapshot &&other) noexcept {
    if (this != &other)
      replace(std::move(other.value_));
    return *this;
  }
  const Tensor &view() const { return value_; }
  bool matches(const Tensor &value) const {
    const auto shape = value.shape();
    const auto strides = value.strides();
    const auto stored_shape = value_.shape();
    const auto stored_strides = value_.strides();
    if (value.dtype() != value_.dtype() || value.device() != value_.device() ||
        shape.size() != stored_shape.size() || strides.size() != stored_strides.size())
      return false;
    // Keep the usual matrix and vector views in a short comparison loop.
    // Larger ranks retain the library's bulk comparison.
    if (shape.size() <= 4 && shape.size() == strides.size()) {
      for (std::size_t axis = 0; axis < shape.size(); ++axis)
        if (shape[axis] != stored_shape[axis] || strides[axis] != stored_strides[axis])
          return false;
      return true;
    }
    return std::equal(shape.begin(), shape.end(), stored_shape.begin()) &&
           std::equal(strides.begin(), strides.end(), stored_strides.begin());
  }
  bool operator==(const TensorSnapshot &other) const {
    return matches(other.value_);
  }
  std::size_t cache_hash() const { return hash_view(value_); }
  static std::size_t hash_view(const Tensor &value) {
    const auto shape = value.shape();
    const auto strides = value.strides();
    auto seed = shape.size();
    for (auto dimension : shape)
      sdk::cache_hash_combine(seed, std::hash<Tensor::Size>{}(dimension));
    auto stride_hash = strides.size();
    for (auto stride : strides)
      sdk::cache_hash_combine(stride_hash, std::hash<Tensor::Stride>{}(stride));
    sdk::cache_hash_combine(seed, stride_hash);
    sdk::cache_hash_combine(seed, static_cast<std::size_t>(value.dtype()));
    sdk::cache_hash_combine(seed,
                            static_cast<std::size_t>(value.device().type()));
    sdk::cache_hash_combine(seed,
                            static_cast<std::size_t>(value.device().index()));
    return seed;
  }

private:
  static_assert(std::is_nothrow_move_constructible_v<Tensor>,
                "snapshot replacement requires no-throw RT metadata moves");
  // TensorView deliberately has no assignment. Copy into a temporary first;
  // replacing the member with a noexcept move preserves strong exception
  // safety.
  void replace(Tensor &&replacement) noexcept {
    value_.~Tensor();
    ::new (static_cast<void *>(&value_)) Tensor(std::move(replacement));
  }
  Tensor value_;
};
template <> struct Snapshot<Tensor> {
  using Type = TensorSnapshot;
  static Type take(const Tensor &value) { return Type(value); }
  static bool matches(const Tensor &value, const Type &stored) {
    return stored.matches(value);
  }
};
template <class T> struct Snapshot<std::optional<T>> {
  using Type = std::optional<typename Snapshot<T>::Type>;
  static Type take(const std::optional<T> &value) {
    return value ? Type{Snapshot<T>::take(*value)} : std::nullopt;
  }
  static bool matches(const std::optional<T> &value, const Type &stored) {
    return value.has_value() == stored.has_value() &&
           (!value || Snapshot<T>::matches(*value, *stored));
  }
};
template <class T> struct Snapshot<std::vector<T>> {
  using Type = std::vector<typename Snapshot<T>::Type>;
  static Type take(const std::vector<T> &values) {
    Type result;
    result.reserve(values.size());
    for (const auto &value : values)
      result.push_back(Snapshot<T>::take(value));
    return result;
  }
  static bool matches(const std::vector<T> &values, const Type &stored) {
    if (values.size() != stored.size())
      return false;
    for (std::size_t i = 0; i < values.size(); ++i)
      if (!Snapshot<T>::matches(values[i], stored[i]))
        return false;
    return true;
  }
};
template <class... T> struct Snapshot<std::tuple<T...>> {
  using Type = std::tuple<typename Snapshot<T>::Type...>;
  // Accept borrowed tuples directly. Converting them to tuple<T...> first
  // would copy every Tensor/list/string before taking the owning snapshot.
  template <class Tuple> static Type take(const Tuple &value) {
    return take_ignoring(value, std::index_sequence<>{});
  }
  template <class Tuple>
  static bool matches(const Tuple &value, const Type &stored) {
    return matches_ignoring(value, stored, std::index_sequence<>{});
  }
  template <class Tuple, std::size_t... Ignored>
  static Type take_ignoring(const Tuple &value,
                            std::index_sequence<Ignored...> ignored) {
    static_assert(std::tuple_size_v<Tuple> == sizeof...(T));
    static_assert(((Ignored < sizeof...(T)) && ...));
    return take_impl(value, ignored, std::index_sequence_for<T...>{});
  }
  template <class Tuple, std::size_t... Ignored>
  static bool matches_ignoring(const Tuple &value, const Type &stored,
                               std::index_sequence<Ignored...> ignored) {
    static_assert(std::tuple_size_v<Tuple> == sizeof...(T));
    static_assert(((Ignored < sizeof...(T)) && ...));
    return matches_impl(value, stored, ignored,
                        std::index_sequence_for<T...>{});
  }

private:
  template <std::size_t I, class Tuple, std::size_t... Ignored>
  static auto take_one(const Tuple &value, std::index_sequence<Ignored...>) {
    using ValueSnapshot = Snapshot<std::tuple_element_t<I, std::tuple<T...>>>;
    if constexpr (((I == Ignored) || ...))
      return typename ValueSnapshot::Type{};
    else
      return ValueSnapshot::take(std::get<I>(value));
  }
  template <class Tuple, std::size_t... Ignored, std::size_t... I>
  static Type take_impl(const Tuple &value,
                        std::index_sequence<Ignored...> ignored,
                        std::index_sequence<I...>) {
    return Type{take_one<I>(value, ignored)...};
  }
  template <std::size_t I, class Tuple, std::size_t... Ignored>
  static bool matches_one(const Tuple &value, const Type &stored,
                          std::index_sequence<Ignored...>) {
    if constexpr (((I == Ignored) || ...))
      return true;
    else
      return Snapshot<std::tuple_element_t<I, std::tuple<T...>>>::matches(
          std::get<I>(value), std::get<I>(stored));
  }
  template <class Tuple, std::size_t... Ignored, std::size_t... I>
  static bool matches_impl(const Tuple &value, const Type &stored,
                           std::index_sequence<Ignored...> ignored,
                           std::index_sequence<I...>) {
    return (matches_one<I>(value, stored, ignored) && ...);
  }
};

template <class T> void find_device(const T &, std::optional<Device> &) {}
inline void find_device(const Tensor &value, std::optional<Device> &result) {
  if (!result)
    result = value.device();
}
template <class T>
void find_device(const std::optional<T> &value, std::optional<Device> &result) {
  if (value)
    find_device(*value, result);
}
template <class T>
void find_device(const std::vector<T> &values, std::optional<Device> &result) {
  for (const auto &value : values)
    find_device(value, result);
}
template <class... T> Device arguments_device(const std::tuple<T...> &args) {
  std::optional<Device> device;
  std::apply([&](const auto &...value) { (find_device(value, device), ...); },
             args);
  if (!device)
    throw std::invalid_argument("legacy call has no dispatch tensor");
  return *device;
}

class SelectionConfiguration;
// A null stream is valid in both paths. This tag is local to selection.
enum class Preparation { Other, CachedCall, Object };
// Ordinary SDK attributes own a complete immutable virtual Clone. The pinned
// legacy selection scope borrows only synchronously; every copy/move detaches
// into an exact known value snapshot or an explicit opaque legacy-only value.
struct Configuration {
  std::shared_ptr<const Config> value;
  explicit Configuration(const Config &config) : value(config.Clone()) {
    if (!value)
      throw std::invalid_argument("Config::Clone returned null");
  }
  Configuration(const Configuration &other)
      : value(other.borrowed_ ? configuration_snapshot(*other.borrowed_)
                              : other.value),
        opaque_(other.opaque_ || (other.borrowed_ && !value)) {}
  Configuration(Configuration &&other)
      : value(other.borrowed_ ? configuration_snapshot(*other.borrowed_)
                              : std::move(other.value)),
        opaque_(other.opaque_ || (other.borrowed_ && !value)) {}
  Configuration &operator=(const Configuration &other) {
    if (this != &other) {
      Configuration replacement(other);
      value = std::move(replacement.value);
      borrowed_ = nullptr;
      opaque_ = replacement.opaque_;
      report_provider_rejection_ = true;
    }
    return *this;
  }
  Configuration &operator=(Configuration &&other) {
    if (this != &other) {
      Configuration replacement(std::move(other));
      value = std::move(replacement.value);
      borrowed_ = nullptr;
      opaque_ = replacement.opaque_;
      report_provider_rejection_ = true;
    }
    return *this;
  }
  const Config &get() const {
    if (borrowed_)
      return *borrowed_;
    if (!value)
      throw std::invalid_argument(
          "opaque legacy configuration has no strict snapshot");
    return *value;
  }
  bool strict_snapshot_available() const { return borrowed_ || bool(value); }
  Preparation preparation() const { return preparation_; }
  bool report_provider_rejection() const { return report_provider_rejection_; }
  bool operator==(const Configuration &other) const {
    if (opaque_ || other.opaque_)
      throw std::invalid_argument(
          "opaque legacy configuration cannot be compared");
    return value == other.value;
  }

private:
  friend class SelectionConfiguration;
  struct Borrow {};
  Configuration(Borrow, const Config &config) : borrowed_(&config) {}
  const Config *borrowed_ = nullptr;
  bool opaque_ = false;
  // Only the stack selection scope may omit a reason. Owning copies and
  // moves default to ordinary diagnostic behavior.
  bool report_provider_rejection_ = true;
  Preparation preparation_ = Preparation::Other;
};
class SelectionConfiguration {
public:
  enum class ProviderRejection { Report, Discard };
  SelectionConfiguration(
      const Config &config, bool pinned,
      ProviderRejection rejection = ProviderRejection::Report,
      Preparation preparation = Preparation::Other)
      : attrs_(pinned ? Configuration(Configuration::Borrow{}, config)
                      : Configuration(config)) {
    attrs_.preparation_ = preparation;
    attrs_.report_provider_rejection_ = rejection == ProviderRejection::Report;
  }
  SelectionConfiguration(const SelectionConfiguration &) = delete;
  SelectionConfiguration(SelectionConfiguration &&) = delete;
  ~SelectionConfiguration() { attrs_.borrowed_ = nullptr; }
  const Configuration &attrs() const { return attrs_; }
  bool borrows_source() const noexcept { return attrs_.borrowed_ != nullptr; }

private:
  Configuration attrs_;
};

template <class T> void check_structure(const T &) {}
inline void check_structure(const Tensor &value) {
  if (value.shape().size() != value.strides().size())
    throw std::invalid_argument("tensor shape/stride rank mismatch");
}
template <class T> void check_structure(const std::optional<T> &value) {
  if (value)
    check_structure(*value);
}
template <class T> void check_structure(const std::vector<T> &values) {
  for (const auto &value : values)
    check_structure(value);
}

template <class Tag, class Tuple, class Ignored = std::index_sequence<>>
struct TupleContract;
template <class Tag, class... T, std::size_t... Ignored>
struct TupleContract<Tag, std::tuple<T...>, std::index_sequence<Ignored...>> {
  // This view is borrowed only for the synchronous prepare/execute call.
  // Plans retain Metadata and Configuration, never these argument references.
  using Values = std::tuple<T...>;
  using InvocationOnly = std::index_sequence<Ignored...>;
  using Args = std::tuple<const T &...>;
  using Attrs = Configuration;
  using Metadata = typename Snapshot<Values>::Type;
  inline static constexpr const char *key = Tag::key;
  inline static constexpr const char *hash = Tag::hash;
  static Metadata metadata(const Args &args) {
    return Snapshot<Values>::take_ignoring(args, InvocationOnly{});
  }
  static bool matches_metadata(const Args &args, const Metadata &stored) {
    return Snapshot<Values>::matches_ignoring(args, stored, InvocationOnly{});
  }
  static Support validate(const Context &ctx, const Args &args,
                          const Attrs &attrs, bool) {
    if (!attrs.strict_snapshot_available())
      return Support::No(
          "opaque legacy configuration cannot use strict execution");
    return validate_binding(ctx, args);
  }
  static Support validate_binding(const Context &ctx, const Args &args) {
    try {
      if (arguments_device(args) != ctx.device)
        return Support::No("dispatch tensor differs from context device");
      std::apply([](const auto &...value) { (check_structure(value), ...); },
                 args);
      return Support::Yes();
    } catch (const std::invalid_argument &error) {
      return Support::No(error.what());
    }
  }
};

template <class Family> struct StoredExecution : PlanState {
  explicit StoredExecution(Device device) : prepared_device_(device) {}
  Device prepared_device() const { return prepared_device_; }
  virtual bool has_binding() const = 0;
  virtual void reset_owner() noexcept = 0;
  virtual void run_binding(const Context &, const typename Family::Args &,
                           const typename Family::InvocationState &) = 0;

private:
  Device prepared_device_;
};

template <class Contract>
struct StoredPlan final : StoredExecution<typename Contract::ExecutionFamily> {
  using Family = typename Contract::ExecutionFamily;
  explicit StoredPlan(sdk::Plan<Contract> &&value)
      : StoredExecution<Family>(value.prepared_device()),
        plan(std::move(value)),
        has_binding_(plan.template has_binding<Family>()) {}
  std::size_t workspace_size_in_bytes() const override {
    return plan.workspace_size_in_bytes();
  }
  bool capture_safe() const override { return plan.capture_safe(); }
  bool has_binding() const override { return has_binding_; }
  void reset_owner() noexcept override {
    plan.template reset_binding_owner<Family>();
  }
  void
  update_configuration(typename Family::ConfigurationUpdate update) override {
    if (!has_binding_)
      throw std::invalid_argument(
          "unqualified prepared provider has no configuration update protocol");
    plan.template update_binding_configuration<Family>(std::move(update));
  }
  void run_binding(const Context &ctx, const typename Family::Args &args,
                   const typename Family::InvocationState &state) override {
    plan.template run_binding<Family>(ctx, args, state);
  }
  sdk::Plan<Contract> plan;

private:
  bool has_binding_;
};

// One allocation contains the public facade and its typed state. The native
// object remains owned by the ordinary Plan/Kernel chain. Destruction releases
// this member (including native Config/consumed Handle owners) before the base
// Operator releases any still-pending wrapper Handle Clone.
template <class Key, class Contract>
class StoredOperator final : public Operator<Key> {
public:
  explicit StoredOperator(sdk::Plan<Contract> &&plan)
      : state_(std::move(plan)) {
    this->bind_member_state(state_);
  }
  StoredOperator(const StoredOperator &) = delete;
  StoredOperator &operator=(const StoredOperator &) = delete;
  StoredOperator(StoredOperator &&) = delete;
  StoredOperator &operator=(StoredOperator &&) = delete;

private:
  StoredPlan<Contract> state_;
};

template <class Contract>
Policy selection_policy(const sdk::Registry &registry, const Context &context,
                        const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs,
                        std::size_t slot);
inline bool device_enabled(Device::Type device);
template <class Contract>
Policy
construction_policy(const sdk::Registry &registry, const Context &context,
                    const typename Contract::Args &args,
                    const typename Contract::Attrs &attrs, std::size_t slot) {
  try {
    return selection_policy<Contract>(registry, context, args, attrs, slot);
  } catch (const sdk::LegacySelectionError &error) {
    // The discriminator is internal. Public Make/Call retain the original
    // exact exception type; provider/constructor/execute exceptions are never
    // caught by this selection-only boundary.
    throw std::invalid_argument(error.what());
  }
}

// A frozen-registry policy memo, not a plan cache or dispatcher. Own identity
// prevents address reuse, and all candidates must carry explicit qualification.
template <class Contract>
bool legacy_configuration_qualified(const sdk::Registry &registry,
                                    Device::Type device, std::size_t slot) {
  struct Memo {
    std::shared_ptr<const int> identity;
    Device::Type device{};
    std::size_t slot = 0;
    bool qualified = false;
  };
  thread_local Memo memo;
  const auto &identity = registry.cache_identity();
  if (memo.identity != identity || memo.device != device || memo.slot != slot) {
    const auto qualified =
        compat::LegacyRegistry::configuration_qualified<Contract>(registry, device,
                                                                   slot);
    memo.identity = identity;
    memo.device = device;
    memo.slot = slot;
    memo.qualified = qualified;
  }
  return memo.qualified;
}

template <class Contract, class Owner, class = void>
struct HasMatchingLegacyOwner : std::false_type {};
template <class Contract, class Owner>
struct HasMatchingLegacyOwner<
    Contract, Owner,
    std::void_t<typename Contract::ExecutionFamily::OwnerInterface>>
    : std::is_same<typename Contract::ExecutionFamily::OwnerInterface, Owner> {
};

template <class Key, class Contract>
std::unique_ptr<Operator<Key>> make(const Config &config,
                                    const typename Contract::Args &args) {
  const auto &registry = sdk::global_registry();
  Context ctx(arguments_device(args));
  if (!device_enabled(ctx.device.type()))
    throw std::invalid_argument("operator device is not enabled");
  const SelectionConfiguration selection(
      config, legacy_configuration_qualified<Contract>(
                  registry, ctx.device.type(), config.implementation_index()) ||
                  !compat::LegacyRegistry::has_route<Contract>(
                      registry, ctx.device.type(), config.implementation_index()),
      SelectionConfiguration::ProviderRejection::Report, Preparation::Object);
  const auto &attrs = selection.attrs();
  if constexpr (HasMatchingLegacyOwner<Contract, Operator<Key>>::value) {
    return compat::LegacyRegistry::owner<Contract>(
        registry, ctx, args, attrs, config.implementation_index(),
        selection.borrows_source(),
        [](sdk::Plan<Contract> &&plan) -> std::unique_ptr<Operator<Key>> {
          return std::make_unique<StoredOperator<Key, Contract>>(
              std::move(plan));
        });
  } else {
    return std::make_unique<StoredOperator<Key, Contract>>(
        compat::LegacyRegistry::prepare_object<Contract>(
            registry, ctx, args, attrs, config.implementation_index(),
            selection.borrows_source()));
  }
}
template <auto... Devices>
constexpr auto legacy_enabled_devices(List<Devices...>) {
  std::array<bool, static_cast<std::size_t>(Device::Type::kCount)> enabled{};
  ((enabled[static_cast<std::size_t>(Devices)] = DeviceEnabled<Devices>::value),
   ...);
  return enabled;
}

inline constexpr auto legacy_device_flags =
    legacy_enabled_devices(AllDeviceTypes{});

inline bool device_enabled(Device::Type device) {
  const auto index = static_cast<std::size_t>(device);
  return index < legacy_device_flags.size() && legacy_device_flags[index];
}

inline auto frozen_legacy_default_slots(const sdk::Registry &registry,
                                        const char *op) {
  std::array<std::optional<std::size_t>, legacy_device_flags.size()> slots{};
  for (std::size_t index = 0; index < slots.size(); ++index) {
    if (!legacy_device_flags[index])
      continue;
    const auto active =
        compat::LegacyRegistry::indices(registry, op, static_cast<Device::Type>(index));
    if (!active.empty())
      slots[index] = active.front();
  }
  return slots;
}

template <class Contract>
Policy selection_policy(const sdk::Registry &registry, const Context &context,
                        const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs,
                        std::size_t slot) {
  if (!device_enabled(context.device.type()))
    throw std::invalid_argument("operator device is not enabled");
  // Only selection errors are normalized here. Construction and execution
  // exceptions from the chosen native provider propagate unchanged.
  return compat::LegacyRegistry::policy<Contract>(registry, context, args, attrs, slot);
}
template <class Contract>
bool can(const Config &config, const typename Contract::Args &args) {
  using First = std::decay_t<std::tuple_element_t<0, typename Contract::Args>>;
  if constexpr (std::is_same_v<First, std::vector<Tensor>>)
    if (std::get<0>(args).empty())
      return false;
  const auto &registry = sdk::global_registry();
  const auto device = arguments_device(args);
  if (!device_enabled(device.type()))
    return false;
  const auto read_slot = [&] { return config.implementation_index(); };
  return compat::LegacyRegistry::can<Contract>(
      registry, device, args, read_slot(),
      [&](const Context &ctx) {
        return SelectionConfiguration(
            config, legacy_configuration_qualified<Contract>(
                        registry, ctx.device.type(), read_slot()) ||
                        !compat::LegacyRegistry::has_route<Contract>(
                            registry, ctx.device.type(), read_slot()),
            SelectionConfiguration::ProviderRejection::Discard);
      },
      read_slot);
}
template <class Contract>
void submit_legacy_call(sdk::Plan<Contract> &plan, const Context &context,
                        const Handle &handle,
                        const typename Contract::Args &args) {
  using Family = typename Contract::ExecutionFamily;
  if (!plan.template has_binding<Family>()) {
    // New, unqualified providers keep the strict typed submission protocol.
    plan.call(context, args);
    return;
  }
  const auto submit = [&](const Handle &effective_handle) {
    // The old instance saves a Clone, but reads execution fields from the
    // supplied Handle. Clone overrides may deliberately return other fields.
    auto saved_handle = effective_handle.Clone();
    bool handle_pending = true;
    Context ctx(context.device);
    ctx.stream = effective_handle.stream();
    ctx.workspace = effective_handle.workspace();
    ctx.workspace_size_in_bytes = effective_handle.workspace_size_in_bytes();
    const typename Family::InvocationState state{
        InvocationState::Mode::LegacyObject, &saved_handle, &handle_pending};
    plan.template run_binding<Family>(
        ctx,
        typename Family::Args{std::in_place_index<Contract::overload_index>,
                              args},
        state);
  };
  const auto required = plan.template binding_workspace_size_in_bytes<Family>();
  if (required == 0 || handle.workspace() != nullptr ||
      handle.workspace_size_in_bytes() != 0) {
    submit(handle);
    return;
  }
  auto lease = handle.acquire_workspace(required);
  if (!lease.data) {
    submit(handle);
    return;
  }
  if (lease.size_in_bytes < required)
    throw std::invalid_argument(
        "operator workspace lease is missing or too small");
  // The original leased path clones once to attach storage and once again in
  // instance submission. Keep both virtual Clone calls and the lease lifetime.
  auto invocation_handle = handle.Clone();
  invocation_handle->set_workspace(lease.data.get());
  invocation_handle->set_workspace_size_in_bytes(lease.size_in_bytes);
  submit(*invocation_handle);
}

template <class Contract> struct LegacyPlanSubmit {
  const Handle &handle;
  void operator()(sdk::Plan<Contract> &plan, const Context &context,
                  const typename Contract::Args &args) const {
    submit_legacy_call(plan, context, handle, args);
  }
  bool preserve_on_failure(const sdk::Plan<Contract> &plan) const {
    // The original static Call retains its selected object even when Clone,
    // allocation or native execution throws. Ordinary typed plans keep the
    // core's existing failure invalidation policy, with no execution retry.
    return plan.template has_binding<typename Contract::ExecutionFamily>();
  }
};

// Borrow all metadata while probing. Invocation-only arguments must hash
// exactly like their default-initialized fields in the owning snapshot.
// The cache still checks full metadata and the configuration on collisions.
template <class Contract> struct LiveCallCacheHash : sdk::detail::LivePlanCacheHash {
  using Args = typename Contract::Args;
  std::size_t hash_args(const Args &args, const ConfigurationKey &key) const {
    auto seed = hash_tuple(args, std::make_index_sequence<std::tuple_size_v<Args>>{});
    sdk::cache_hash_combine(seed, key.cache_hash());
    return seed;
  }

private:
  template <std::size_t... I>
  static std::size_t hash_tuple(const Args &args, std::index_sequence<I...>) {
    std::size_t seed = sizeof...(I);
    (sdk::cache_hash_combine(seed, hash_one<I>(args, typename Contract::InvocationOnly{})), ...);
    return seed;
  }
  template <std::size_t I, std::size_t... Ignored>
  static std::size_t hash_one(const Args &args, std::index_sequence<Ignored...>) {
    if constexpr (((I == Ignored) || ...)) {
      using Stored = std::tuple_element_t<I, typename Contract::Metadata>;
      return sdk::CacheHash<Stored>::get(Stored{});
    } else {
      return argument_hash(std::get<I>(args));
    }
  }
  template <class T> static std::size_t argument_hash(const T &value) {
    using Stored = typename Snapshot<T>::Type;
    if constexpr (std::is_same_v<T, Stored>)
      return sdk::CacheHash<Stored>::get(value);
    else
      return sdk::CacheHash<Stored>::get(Snapshot<T>::take(value));
  }
  static std::size_t argument_hash(const Tensor &value) {
    return TensorSnapshot::hash_view(value);
  }
  template <class T> static std::size_t argument_hash(const std::vector<T> &values) {
    std::size_t seed = values.size();
    for (const auto &value : values)
      sdk::cache_hash_combine(seed, argument_hash(value));
    return seed;
  }
  template <class T> static std::size_t argument_hash(const std::optional<T> &value) {
    std::size_t seed = value.has_value();
    if (value)
      sdk::cache_hash_combine(seed, argument_hash(*value));
    return seed;
  }
};

template <class Contract>
void call(const Handle &handle, const Config &config,
          const typename Contract::Args &args) {
  const auto &registry = sdk::global_registry();
  auto ctx = context(handle, arguments_device(args));
  const auto pinned = legacy_configuration_qualified<Contract>(
      registry, ctx.device.type(), config.implementation_index());
  auto prepare = [&] {
    if (!device_enabled(ctx.device.type()))
      throw std::invalid_argument("operator device is not enabled");
    const SelectionConfiguration selection(
        config,
        pinned || !compat::LegacyRegistry::has_route<Contract>(
                      registry, ctx.device.type(), config.implementation_index()),
        SelectionConfiguration::ProviderRejection::Report, Preparation::CachedCall);
    const auto &attrs = selection.attrs();
    // A cold Call still owns the ordinary complete strict Plan. Only the
    // duplicate selection/support pass and transient Policy ID are removed.
    return compat::LegacyRegistry::prepare<Contract>(
        registry, ctx, args, attrs, config.implementation_index());
  };
  auto key =
      pinned ? legacy_configuration_key<typename Contract::OperatorKey>(config)
             : configuration_key(config);
  if (pinned)
    append_legacy_argument_key<Contract>(key, args);
  const LegacyPlanSubmit<Contract> submit{handle};
  if (!key.known) {
    auto plan = prepare();
    submit(plan, ctx, args);
  } else {
    sdk::cached_call<Contract>(registry, ctx, args, key, prepare,
                               LiveCallCacheHash<Contract>{}, submit);
  }
}
template <class Key, class Contract>
void invoke(const Operator<Key> &op, const Handle &,
            const typename Contract::Args &args) {
  using Family = typename Contract::ExecutionFamily;
  auto &family = op.prepared_execution();
  if (family.has_binding()) {
    auto ctx = op.execution_context(family.prepared_device());
    const typename Family::InvocationState state{
        InvocationState::Mode::LegacyObject, op.pending_handle_update(),
        op.pending_handle_flag()};
    family.run_binding(ctx,
                       typename Family::Args{
                           std::in_place_index<Contract::overload_index>, args},
                       state);
    return;
  }
  // Unqualified providers retain the strict, same-overload typed protocol.
  // This choice occurs before execution, never as a catch-and-retry fallback.
  auto *state = dynamic_cast<StoredPlan<Contract> *>(&op.prepared_state());
  if (!state)
    throw std::invalid_argument("prepared overload differs from invocation");
  state->plan.run(op.execution_context(arguments_device(args)), args);
}
} // namespace infini::ops::compat
