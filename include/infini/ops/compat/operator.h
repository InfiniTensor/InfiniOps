#pragma once
#include <dispatcher.h>
#include <infini/ops/provider_sdk.h>

#include <atomic>
#include <cassert>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

namespace infini::ops {
namespace detail {
template <class Value, auto... Values>
constexpr bool ListContains(Value value, List<Values...>) {
  return ((value == static_cast<Value>(Values)) || ...);
}
template <class T, class = void> struct IsTensorLike : std::false_type {};
template <class T>
struct IsTensorLike<T,
                    std::void_t<decltype(std::declval<const T &>().data()),
                                decltype(std::declval<const T &>().shape()),
                                decltype(std::declval<const T &>().strides()),
                                decltype(std::declval<const T &>().dtype()),
                                decltype(std::declval<const T &>().device())>>
    : std::true_type {};
template <class T,
          std::enable_if_t<IsTensorLike<std::decay_t<T>>::value, int> = 0>
Tensor AsCallArg(const T &tensor) {
  return Tensor{tensor};
}
template <class T,
          std::enable_if_t<!IsTensorLike<std::decay_t<T>>::value, int> = 0>
const T &AsCallArg(const T &value) {
  return value;
}
template <class Key, class TensorLike, class Args, class = void>
struct HasMakeReturnValueImpl : std::false_type {};
template <class Key, class TensorLike, class... Args>
struct HasMakeReturnValueImpl<
    Key, TensorLike, std::tuple<Args...>,
    std::void_t<decltype(Key::MakeReturnValue(
        std::declval<const TensorLike &>(), std::declval<const Args &>()...))>>
    : std::true_type {};
template <class Key, class... Args>
struct HasMakeReturnValueImpl<Key, Tensor, std::tuple<Args...>>
    : std::false_type {};
template <class Key, class TensorLike, class... Args>
using HasMakeReturnValue =
    HasMakeReturnValueImpl<Key, std::decay_t<TensorLike>, std::tuple<Args...>>;
} // namespace detail
class Config {
public:
  virtual ~Config() = default;
  virtual std::unique_ptr<Config> Clone() const {
    return std::make_unique<Config>(*this);
  }
  virtual bool requires_config_aware_provider() const { return false; }
  std::size_t implementation_index() const { return index_.value_or(0); }
  void set_implementation_index(std::size_t index) { index_ = index; }
  bool needs_implementation_resolution() const { return !index_; }
  static constexpr std::size_t kAutomaticImplementation =
      std::numeric_limits<std::size_t>::max();
  static Config Automatic() {
    Config value;
    value.set_implementation_index(kAutomaticImplementation);
    return value;
  }

private:
  std::optional<std::size_t> index_;
};

class Handle {
public:
  using WorkspaceLease = infini::ops::WorkspaceLease;
  virtual ~Handle() = default;
  virtual std::unique_ptr<Handle> Clone() const {
    return std::make_unique<Handle>(*this);
  }
  virtual WorkspaceLease acquire_workspace(std::size_t) const { return {}; }
  void *stream() const { return stream_; }
  void *workspace() const { return workspace_; }
  std::size_t workspace_size_in_bytes() const { return bytes_; }
  void set_stream(void *value) { stream_ = value; }
  void set_workspace(void *value) { workspace_ = value; }
  void set_workspace_size_in_bytes(std::size_t value) { bytes_ = value; }

private:
  void *stream_ = nullptr;
  void *workspace_ = nullptr;
  std::size_t bytes_ = 0;
};

namespace compat {
template <class Key> struct Binding;
template <class Key> struct ExecutionFamily;
template <class Family> struct StoredExecution;
struct InvocationState {
  enum class Mode { CanonicalContext, LegacyObject };
  Mode mode = Mode::CanonicalContext;
  std::unique_ptr<Handle> *handle_update = nullptr;
  bool *handle_pending = nullptr;
  bool require_workspace_validation() const {
    return mode == Mode::CanonicalContext;
  }
};
// One exported storage definition per public Key is emitted by its bridge.
// All overloads and external consumers must observe the same counter, including
// builds with hidden default visibility or separate Windows DLL consumers.
template <class Key> struct CacheEpoch {
  static std::atomic<std::size_t> value;
};
struct PlanState {
  virtual ~PlanState() = default;
  virtual std::size_t workspace_size_in_bytes() const = 0;
  virtual bool capture_safe() const = 0;
  virtual void reset_owner() noexcept {}
  // This owner-transfer entry has no ExecutionFamily dependency. Internal
  // native helper Keys have no public catalog/family and still instantiate
  // Operator's virtual table. Only a real stored plan supplies the typed hop.
  virtual void update_configuration(std::unique_ptr<Config>) {
    throw std::invalid_argument(
        "unqualified prepared provider has no configuration update protocol");
  }
};
inline Context context(const Handle &handle, Device device) {
  Context result(device);
  result.stream = handle.stream();
  result.workspace = handle.workspace();
  result.workspace_size_in_bytes = handle.workspace_size_in_bytes();
  result.acquire_workspace = [&handle](std::size_t bytes) {
    return handle.acquire_workspace(bytes);
  };
  return result;
}
} // namespace compat

// Execution storage only. There is no provider discovery, selection, cache,
// tuning, or static registry in this base.
class OperatorBase {
public:
  virtual ~OperatorBase() = default;
  virtual std::size_t workspace_size_in_bytes() const { return 0; }
  virtual bool capture_safe() const { return false; }
  void set_handle(const Handle &handle) {
    auto replacement = handle.Clone();
    // Clone failure leaves the old snapshot untouched. Successful assignment,
    // including an explicit null Clone, retires the previous native owner now.
    on_handle_replacement();
    handle_ptr_ = std::move(replacement);
    handle_update_pending_ = true;
  }
  void set_config(const Config &config) {
    auto replacement = config.Clone();
    if (!on_config_replacement(replacement))
      config_ptr_ = std::move(replacement);
  }
  // Native preparation clones after construction, then normalizes only the
  // saved object's slot. Selection and construction observe the original.
  void initialize_config(const Config &config, std::size_t slot) {
    auto replacement = config.Clone();
    if (!replacement)
      throw std::invalid_argument(
          "Config::Clone returned null during preparation");
    replacement->set_implementation_index(slot);
    config_ptr_ = std::move(replacement);
  }
  void replace_config_snapshot(std::unique_ptr<Config> replacement) noexcept {
    config_ptr_ = std::move(replacement);
  }
  void set_stream(void *value) { stream_ = value; }
  void set_workspace(void *value) { workspace_ = value; }
  void set_workspace_size_in_bytes(std::size_t value) {
    workspace_size_in_bytes_ = value;
  }
  // Imported kernels own a plain Handle containing only execution fields.
  // Allocate it during preparation and update it on submission. The public
  // wrapper still clones the caller's dynamic Handle for its original protocol.
  void bind_imported_context(const Context &context) {
    if (!handle_ptr_)
      handle_ptr_ = std::make_unique<Handle>();
    handle_ptr_->set_stream(context.stream);
    handle_ptr_->set_workspace(context.workspace);
    handle_ptr_->set_workspace_size_in_bytes(context.workspace_size_in_bytes);
    stream_ = context.stream;
    workspace_ = context.workspace;
    workspace_size_in_bytes_ = context.workspace_size_in_bytes;
  }
  void bind_legacy_context(const Context &context,
                           const compat::InvocationState &state) {
    if (state.handle_update && state.handle_pending && *state.handle_pending) {
      handle_ptr_ = std::move(*state.handle_update);
      *state.handle_pending = false;
    }
    // The clone and execution fields are intentionally independent. A Clone
    // override may change its fields, and set_handle alone never sets these.
    stream_ = context.stream;
    workspace_ = context.workspace;
    workspace_size_in_bytes_ = context.workspace_size_in_bytes;
  }
  void clear_handle_snapshot() noexcept {
    handle_ptr_.reset();
    handle_update_pending_ = false;
  }
  Context execution_context(Device device) const {
    Context result(device);
    result.stream = stream_;
    result.workspace = workspace_;
    result.workspace_size_in_bytes = workspace_size_in_bytes_;
    return result;
  }
  std::unique_ptr<Handle> *pending_handle_update() const {
    return handle_update_pending_ ? &handle_ptr_ : nullptr;
  }
  bool *pending_handle_flag() const {
    return handle_update_pending_ ? &handle_update_pending_ : nullptr;
  }

protected:
  virtual void on_handle_replacement() noexcept {}
  virtual bool on_config_replacement(std::unique_ptr<Config> &) {
    return false;
  }
  mutable std::unique_ptr<Handle> handle_ptr_;
  std::unique_ptr<Config> config_ptr_;
  void *stream_ = nullptr;
  void *workspace_ = nullptr;
  std::size_t workspace_size_in_bytes_ = 0;
  mutable bool handle_update_pending_ = false;
};

template <class Key, Device::Type Dev = Device::Type::kCount,
          std::size_t Slot = 0>
class Operator : public OperatorBase {
public:
  static void clear_cache() {
    compat::CacheEpoch<Key>::value.fetch_add(1, std::memory_order_relaxed);
  }
  Operator() = default;
  explicit Operator(std::unique_ptr<compat::PlanState> plan)
      : plan_(std::move(plan)) {
    auto *typed =
        dynamic_cast<compat::StoredExecution<compat::ExecutionFamily<Key>> *>(
            plan_.get());
    if (!typed || static_cast<compat::PlanState *>(typed) != plan_.get())
      throw std::invalid_argument(
          "prepared execution family differs from operator");
  }
  std::size_t workspace_size_in_bytes() const override {
    return plan_ ? plan_->workspace_size_in_bytes() : 0;
  }
  bool capture_safe() const override { return plan_ && plan_->capture_safe(); }
  compat::PlanState &prepared_state() const {
    if (!plan_)
      throw std::logic_error("operator has no registry plan");
    return *plan_;
  }
  compat::StoredExecution<compat::ExecutionFamily<Key>> &
  prepared_execution() const {
    // The owning constructor checks this type once. Nothing can replace the
    // private plan afterward; repeated submissions need no RTTI lookup here.
    return static_cast<compat::StoredExecution<compat::ExecutionFamily<Key>> &>(
        prepared_state());
  }
  static Config DefaultConfig(Device::Type device) {
    return compat::Binding<Key>::default_config(device);
  }
  static std::vector<std::size_t>
  active_implementation_indices(Device::Type device) {
    return compat::Binding<Key>::indices(device);
  }
  template <class... Args>
  static std::unique_ptr<Operator> Make(const Config &config,
                                        const Args &...args) {
    return compat::Binding<Key>::make(config, args...);
  }
  template <class First, class... Args,
            std::enable_if_t<!std::is_base_of_v<Config, std::decay_t<First>>,
                             int> = 0>
  static std::unique_ptr<Operator> Make(const First &first,
                                        const Args &...args) {
    return compat::Binding<Key>::make_default(first, args...);
  }
  template <class... Args>
  static bool CanMake(const Config &config, const Args &...args) {
    return compat::Binding<Key>::can(config, args...);
  }
  template <class... Args>
  static void Call(const Handle &handle, const Config &config,
                   const Args &...args) {
    compat::Binding<Key>::call(handle, config, args...);
  }
  template <class First, class... Args,
            std::enable_if_t<
                !std::is_base_of_v<Handle, std::decay_t<First>> &&
                    !detail::HasMakeReturnValue<Key, First, Args...>::value,
                int> = 0>
  static void Call(const First &first, const Args &...args) {
    compat::Binding<Key>::call_default(first, args...);
  }
  template <
      class TensorLike, class... Args,
      std::enable_if_t<
          detail::HasMakeReturnValue<Key, TensorLike, Args...>::value, int> = 0>
  static auto Call(const TensorLike &tensor, const Args &...args) {
    auto out = Key::MakeReturnValue(tensor, args...);
    Key::Call(detail::AsCallArg(tensor), detail::AsCallArg(args)...,
              detail::AsCallArg(out));
    return out;
  }
  template <class... Args>
  void operator()(const Handle &handle, const Args &...args) {
    set_handle(handle);
    set_stream(handle.stream());
    set_workspace(handle.workspace());
    set_workspace_size_in_bytes(handle.workspace_size_in_bytes());
    compat::Binding<Key>::invoke(*this, handle, args...);
  }
  template <class First, class... Args,
            std::enable_if_t<!std::is_base_of_v<Handle, std::decay_t<First>>,
                             int> = 0>
  void operator()(const First &first, const Args &...args) const {
    if (plan_) {
      const Handle default_handle;
      compat::Binding<Key>::invoke(
          *this, handle_ptr_ ? *handle_ptr_ : default_handle, first, args...);
    } else
      (*static_cast<const Key *>(this))(first, args...);
  }

protected:
  bool on_config_replacement(std::unique_ptr<Config> &replacement) final {
    if (plan_) {
      plan_->update_configuration(std::move(replacement));
      return true;
    }
    return false;
  }
  void on_handle_replacement() noexcept final {
    if (plan_)
      plan_->reset_owner();
  }
  static constexpr Device::Type device_type_ = Dev;
  static constexpr std::size_t implementation_index_ = Slot;

private:
  std::unique_ptr<compat::PlanState> plan_;
};
} // namespace infini::ops
