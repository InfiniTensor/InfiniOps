#pragma once
#include <infini/ops/build_config.h>
#if INFINIOPS_ENABLE_LM_COMPAT || INFINIOPS_ENABLE_INFINITENSOR_GENERATED_LEGACY
#include <infini/ops/compat/generated.h>
#else
#include <infini/ops/runtime.h>
#if INFINIOPS_ENABLE_BUILTIN_CPU
#include <infini/ops/contracts/add.h>
#endif

#include <limits>
#include <optional>

namespace infini::ops {
class Config {
public:
  virtual ~Config() = default;
  virtual std::unique_ptr<Config> Clone() const {
    return std::make_unique<Config>(*this);
  }
  virtual bool requires_config_aware_provider() const { return false; }
  std::size_t implementation_index() const { return index_.value_or(0); }
  void set_implementation_index(std::size_t value) { index_ = value; }
  bool needs_implementation_resolution() const { return !index_.has_value(); }
  static constexpr std::size_t kAutomaticImplementation =
      std::numeric_limits<std::size_t>::max();
  static Config Automatic() {
    Config result;
    result.index_ = kAutomaticImplementation;
    return result;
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
  void set_stream(void *stream) { stream_ = stream; }
  void set_workspace(void *workspace) { workspace_ = workspace; }
  void set_workspace_size_in_bytes(std::size_t bytes) { bytes_ = bytes; }

private:
  void *stream_ = nullptr;
  void *workspace_ = nullptr;
  std::size_t bytes_ = 0;
};

class Add;
template <class Key, Device::Type = Device::Type::kCount, std::size_t = 0>
class Operator;

// Deliberately only the explicit-out Tensor/Tensor Add forms are implemented.
// This header is a compatibility slice, not the full legacy public SDK.
template <> class Operator<Add> {
public:
  virtual ~Operator() = default;
  virtual std::size_t workspace_size_in_bytes() const = 0;
  virtual bool capture_safe() const = 0;
  INFINIOPS_API static Config DefaultConfig(Device::Type);
  INFINIOPS_API static std::vector<std::size_t>
      active_implementation_indices(Device::Type);
  INFINIOPS_API static bool CanMake(const Config &, Tensor, Tensor, double,
                                    Tensor);
  static bool CanMake(const Config &c, Tensor a, Tensor b, Tensor out) {
    return CanMake(c, a, b, 1.0, out);
  }
  INFINIOPS_API static std::unique_ptr<Operator> Make(const Config &, Tensor,
                                                      Tensor, double, Tensor);
  static std::unique_ptr<Operator> Make(const Config &c, Tensor a, Tensor b,
                                        Tensor out) {
    return Make(c, a, b, 1.0, out);
  }
  static std::unique_ptr<Operator> Make(Tensor a, Tensor b, double alpha,
                                        Tensor out) {
    return Make(DefaultConfig(a.device().type()), a, b, alpha, out);
  }
  static std::unique_ptr<Operator> Make(Tensor a, Tensor b, Tensor out) {
    return Make(a, b, 1.0, out);
  }
  INFINIOPS_API static void Call(const Handle &, const Config &, Tensor, Tensor,
                                 double, Tensor);
  static void Call(const Handle &h, const Config &c, Tensor a, Tensor b,
                   Tensor out) {
    Call(h, c, a, b, 1.0, out);
  }
  static void Call(Tensor a, Tensor b, double alpha, Tensor out) {
    Call(Handle{}, DefaultConfig(a.device().type()), a, b, alpha, out);
  }
  static void Call(Tensor a, Tensor b, Tensor out) { Call(a, b, 1.0, out); }
  void operator()(const Handle &h, Tensor a, Tensor b, double alpha,
                  Tensor out) {
    invoke(h, a, b, alpha, out);
  }
  void operator()(const Handle &h, Tensor a, Tensor b, Tensor out) {
    invoke(h, a, b, 1.0, out);
  }

protected:
  virtual void invoke(const Handle &, Tensor, Tensor, double, Tensor) = 0;
};
class Add : public Operator<Add> {};

namespace detail {
// Submission-only context: its allocator borrows handle and must not outlive
// it. Prepared Plans do not retain this context or its allocator.
INFINIOPS_API Context context_from_handle(const Handle &, Device);
} // namespace detail
} // namespace infini::ops
#endif
