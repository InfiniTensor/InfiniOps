#include <infini/ops/legacy.h>
#if defined(INFINIOPS_TRAIN_ADAPTER)
#include <infini/ops/contracts/add.h>
#endif
#if !INFINIOPS_ENABLE_LM_COMPAT

namespace infini::ops {
namespace {
constexpr auto kMissingLegacyAdd = "legacy Add has no active implementation for CPU";

bool has_legacy_add(Device::Type device) {
#if defined(INFINIOPS_TRAIN_ADAPTER)
  if (device == Device::Type::kNvidia) return true;
#endif
  return INFINIOPS_ENABLE_BUILTIN_CPU && device == Device::Type::kCpu;
}

#if INFINIOPS_ENABLE_BUILTIN_CPU || defined(INFINIOPS_TRAIN_ADAPTER)
Policy legacy_policy(const Config &config, Device::Type device) {
  if (config.requires_config_aware_provider())
    throw std::invalid_argument(
        "typed legacy Config is not supported by the S1 Add slice");
  const auto index = config.implementation_index();
  if (index != 0 && index != Config::kAutomaticImplementation)
    throw std::invalid_argument(
        "legacy Add implementation index is not available");
#if defined(INFINIOPS_TRAIN_ADAPTER)
  if (device == Device::Type::kNvidia) return {"nvidia.cuda.add"};
#endif
  if (!has_legacy_add(device)) throw std::invalid_argument("unsupported legacy Add device");
  return {"cpu.native.add"};
}
// The legacy slice accepts only disjoint FP32 output, including on rebind.
void check_legacy_add(const Context &context, const Tensor &a, const Tensor &b,
                      double alpha, const Tensor &out, bool execution) {
#if defined(INFINIOPS_TRAIN_ADAPTER)
  // Device support and metadata are validated by the typed plan.
  if (context.device.type() == Device::Type::kNvidia) return;
#endif
  auto support = detail::validate_binary_broadcast_f32(context, a, b, out, alpha,
                                                       execution);
  if (!support)
    throw std::invalid_argument(support.reason);
}

class LegacyAdd final : public Add {
public:
  LegacyAdd(sdk::Plan<contracts::Add> plan, double alpha)
      : plan_(std::move(plan)), alpha_(alpha) {}
  std::size_t workspace_size_in_bytes() const override {
    return plan_.workspace_size_in_bytes();
  }
  bool capture_safe() const override { return plan_.capture_safe(); }

protected:
  void invoke(const Handle &handle, Tensor a, Tensor b, double alpha,
              Tensor out) override {
    const auto context = detail::context_from_handle(handle, a.device());
    // Legacy compares by value, then executes with the prepared sign of zero.
    if (alpha != alpha_)
      throw std::invalid_argument("prepared attributes changed");
    check_legacy_add(context, a, b, alpha, out, true);
    plan_.run(context, {a, b, out});
  }

private:
  sdk::Plan<contracts::Add> plan_;
  const double alpha_;
};
#endif
} // namespace

namespace detail {
Context context_from_handle(const Handle &handle, Device device) {
  std::shared_ptr<Handle> owner = handle.Clone();
  if (!owner)
    throw std::invalid_argument("Handle::Clone returned null");
  Context ctx(device);
  ctx.stream = owner->stream();
  ctx.workspace = owner->workspace();
  ctx.workspace_size_in_bytes = owner->workspace_size_in_bytes();
  // Fixed LM deliberately slices Clone() to a plain Handle: cached execution
  // fields must not retain its Runtime callback. Allocate from the original
  // submission handle, which remains alive for this synchronous host call.
  ctx.acquire_workspace = [&handle](std::size_t bytes) {
    return handle.acquire_workspace(bytes);
  };
  return ctx;
}
} // namespace detail

Config Operator<Add>::DefaultConfig(Device::Type device) {
  if (device != Device::Type::kCpu && !has_legacy_add(device))
    throw std::invalid_argument("unsupported legacy Add device");
  if (!has_legacy_add(device))
    throw std::invalid_argument(kMissingLegacyAdd);
  Config config;
  config.set_implementation_index(0);
  return config;
}
std::vector<std::size_t>
Operator<Add>::active_implementation_indices(Device::Type device) {
  return has_legacy_add(device) ? std::vector<std::size_t>{0}
                                : std::vector<std::size_t>{};
}
#if INFINIOPS_ENABLE_BUILTIN_CPU || defined(INFINIOPS_TRAIN_ADAPTER)
bool Operator<Add>::CanMake(const Config &config, Tensor a, Tensor b,
                            double alpha, Tensor out) {
  try {
    const Context context(a.device());
    check_legacy_add(context, a, b, alpha, out, false);
    return static_cast<bool>(sdk::global_registry().can_prepare<contracts::Add>(
        context, {a, b, out}, {alpha}, legacy_policy(config, a.device().type())));
  } catch (const std::invalid_argument &) {
    return false;
  }
}
std::unique_ptr<Operator<Add>> Operator<Add>::Make(const Config &config,
                                                   Tensor a, Tensor b,
                                                   double alpha, Tensor out) {
  const Context context(a.device());
  check_legacy_add(context, a, b, alpha, out, false);
  auto plan = sdk::global_registry().prepare<contracts::Add>(
      context, {a, b, out}, {alpha}, legacy_policy(config, a.device().type()));
  return std::make_unique<LegacyAdd>(std::move(plan), alpha);
}
void Operator<Add>::Call(const Handle &handle, const Config &config, Tensor a,
                         Tensor b, double alpha, Tensor out) {
  auto context = detail::context_from_handle(handle, a.device());
  check_legacy_add(context, a, b, alpha, out, true);
  functional::add(context, a, b, out, {alpha}, legacy_policy(config, a.device().type()));
}
#else
bool Operator<Add>::CanMake(const Config &, Tensor, Tensor, double, Tensor) {
  return false;
}
std::unique_ptr<Operator<Add>>
Operator<Add>::Make(const Config &, Tensor, Tensor, double, Tensor) {
  throw std::invalid_argument(kMissingLegacyAdd);
}
void Operator<Add>::Call(const Handle &, const Config &, Tensor, Tensor, double,
                         Tensor) {
  throw std::invalid_argument(kMissingLegacyAdd);
}
#endif
} // namespace infini::ops
#endif
