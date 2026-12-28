#pragma once
#include <infini/ops/testing/cpu_tensor_cases.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <string>

namespace infini::ops::testing {
struct RunnerOptions {
  std::string device = "cpu", provider, case_filter, compat_group = "cpu";
  std::vector<std::string> selected_cases;
  int device_index = 0;
  bool explicit_provider = false, functional_default = false;
  bool check_default_support = false, contracts_only = false;
  double *elapsed_us = nullptr;
};
// One adapter owns one device/stream. Workspace and tensor allocations stay
// alive until all copies and submissions complete, including exceptional exits.
class Session {
public:
  virtual ~Session() = default;
  virtual Device device() const = 0;
  virtual void *stream() const = 0;
  virtual std::shared_ptr<void> allocate(std::size_t) = 0;
  virtual void upload(void *, const void *, std::size_t) = 0;
  virtual void download(void *, const void *, std::size_t) = 0;
  virtual void synchronize() = 0;
  virtual Context context() {
    Context ctx(device()); ctx.stream = stream();
    ctx.acquire_workspace = [this](std::size_t bytes) {
      auto memory = allocate(bytes); retained_.push_back(memory);
      return WorkspaceLease{std::move(memory), bytes};
    };
    return ctx;
  }
  void record_provider(std::string id) { provider_id_ = std::move(id); }
  const std::string &provider_id() const { return provider_id_; }
  void finish() { synchronize(); retained_.clear(); }
  template<class Attr, class Invoke>
  void run(const TensorCases &cases, const Attr &attrs, Invoke invoke,
           const std::vector<std::pair<std::size_t, std::size_t>> &views = {}) {
    using Half = infini::rt::Float16;
    using BFloat = infini::rt::BFloat16;
    std::vector<BasicTensorCaseStorage<Half, BFloat>> storage;
    std::vector<std::optional<Tensor>> tensors;
    std::vector<void *> pointers;
    std::vector<std::size_t> lengths;
    // Preserve common device alignments, including for vectorized kernels.
    using Fence = std::array<unsigned char, 256>;
    Fence pattern;
    pattern.fill(0xa5);
    std::vector<std::pair<unsigned char *, Fence>> fences;
    fences.reserve(2 * cases.size());
    storage.reserve(cases.size()); tensors.reserve(cases.size());
    try {
      for (const auto &entry : cases) {
        if (!entry.present) { tensors.emplace_back(std::nullopt); pointers.push_back(nullptr); lengths.push_back(0); continue; }
        storage.push_back(make_tensor_case_storage(entry, &Half::FromFloat, &BFloat::FromFloat));
        const auto view = std::find_if(views.begin(), views.end(),
            [&](const auto &v) { return v.first == pointers.size(); });
        void *data = std::visit([&](auto &values) -> void * {
          if (view != views.end()) {
            const auto owner = view->second;
            if (owner >= pointers.size() || !cases[owner].present ||
                entry.host || cases[owner].host || cases[owner].dtype != entry.dtype ||
                lengths[owner] != values.size())
              throw std::invalid_argument("incompatible session view");
            return pointers[owner];
          }
          const auto bytes = values.size() * sizeof(typename std::decay_t<decltype(values)>::value_type);
          if (entry.host) return values.data();
          if (bytes > std::numeric_limits<std::size_t>::max() - 2 * pattern.size())
            throw std::length_error("guarded tensor allocation overflow");
          auto memory = allocate(bytes + 2 * pattern.size());
          auto *base = static_cast<unsigned char *>(memory.get());
          if (!base) throw std::bad_alloc();
          retained_.push_back(std::move(memory));
          auto *pointer = base + pattern.size();
          for (auto *p : {base, pointer + bytes}) {
            fences.emplace_back(p, Fence{});
            upload(p, pattern.data(), pattern.size());
          }
          if (bytes) upload(pointer, values.data(), bytes);
          return pointer;
        }, storage.back());
        lengths.push_back(std::visit([](const auto &v) { return v.size(); }, storage.back()));
        pointers.push_back(data);
        tensors.emplace_back(std::in_place, data, entry.shape, entry.dtype,
          entry.host ? Device(Device::Type::kCpu) : device(), suite_strides(entry.shape, entry.strides));
      }
      invoke(tensors, attrs);
      for (auto &fence : fences) download(fence.second.data(), fence.first, pattern.size());
      synchronize();
      for (const auto &fence : fences)
        if (fence.second != pattern) throw std::runtime_error("tensor storage guard modified");
      for (std::size_t i = 0, j = 0; i < cases.size(); ++i) {
        if (!cases[i].present) continue;
        std::visit([&](auto &values) {
          const auto bytes = values.size() * sizeof(typename std::decay_t<decltype(values)>::value_type);
          if (!cases[i].host && bytes) download(values.data(), pointers[i], bytes);
        }, storage[j++]);
      }
      synchronize();
      for (std::size_t i = 0, j = 0; i < cases.size(); ++i) {
        if (!cases[i].present) continue;
        std::visit([&](const auto &values) {
          check_tensor_case(cases[i], values, [](auto value) -> float {
            using T = decltype(value);
            if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat>) return value.ToFloat();
            else return static_cast<float>(value);
          });
        }, storage[j++]);
      }
      retained_.clear();
    } catch (...) {
      // Never free host staging while an asynchronous copy can still use it.
      try { synchronize(); } catch (...) { std::terminate(); }
      retained_.clear(); throw;
    }
  }
private:
  std::string provider_id_;
  std::vector<std::shared_ptr<void>> retained_;
};
// This signal exits before result comparison. No kernel ran.
struct MetadataChecked {};
struct NotQualified : std::runtime_error {
  using std::runtime_error::runtime_error;
  struct Binding {
    std::string name, dtype;
    std::vector<std::size_t> shape;
    std::vector<std::ptrdiff_t> strides;
    std::size_t offset_mod_16;
  };
  std::vector<Binding> bindings;
  void describe(const char *name, const Tensor &t) {
    const auto *type = rt::kDataTypeToDesc.find(t.dtype());
    const auto shape = t.shape();
    const auto strides = t.strides();
    bindings.push_back({name, type ? std::string(*type) : "unknown",
                        {shape.begin(), shape.end()}, {strides.begin(), strides.end()},
                        reinterpret_cast<std::uintptr_t>(t.data()) % 16});
  }
};
// SDKs built on an older RT can still compile a catalog containing unselected
// boolean cases. A selected case must use a real boolean dtype.
template <class DType = DataType>
DType boolean_case_dtype() {
  if constexpr (infini::ops::detail::HasBoolDType<DType>::value) return DType::kBool;
  throw std::runtime_error("boolean dtype unavailable in this runtime");
}

// Flat and tensor fixtures share dispatch and rejection semantics. Only the
// normal user API call varies with a contract's public function signature.
template <class Contract, class DefaultCall>
void run_contract_case(const sdk::Registry &registry, Session &session, const RunnerOptions &options,
                       const typename Contract::Args &args, const typename Contract::Attrs &attrs,
                       DefaultCall call_default, bool rejection = false) {
  auto ctx = session.context();
  if (options.contracts_only) {
    const auto valid = Contract::validate(ctx, args, attrs, true);
    if (bool(valid) == rejection)
      throw std::runtime_error("unexpected contract result: " + valid.reason);
    if (!rejection) {
      const auto metadata = Contract::metadata(args);
      if (!Contract::matches_metadata(args, metadata))
        throw std::runtime_error("metadata roundtrip failed");
      Context foreign(Device(ctx.device.type(), ctx.device.index() == 0 ? 1 : 0));
      if (Contract::validate(foreign, args, attrs, false) ||
          Contract::validate(foreign, args, attrs, true) ||
          registry.can_prepare<Contract>(foreign, args, attrs))
        throw std::runtime_error("foreign-device binding accepted");
    }
    throw MetadataChecked{};
  }
  const auto providers = registry.provider_ids<Contract>(ctx.device.type());
  if (providers.empty()) throw std::runtime_error("device_not_supported: no provider for contract");
  if (!options.provider.empty() && std::find(providers.begin(), providers.end(), options.provider) == providers.end())
    throw std::runtime_error("provider_missing: " + options.provider);
  const Policy policy{options.provider};
  if (rejection) {
    if (Contract::validate(ctx, args, attrs, false)) throw std::runtime_error("unexpected rejection stage");
    if (registry.can_prepare<Contract>(ctx, args, attrs, policy))
      throw std::runtime_error("expected support query rejection");
    try {
      (void)registry.prepare<Contract>(ctx, args, attrs, policy);
    } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("expected prepare rejection");
  }
  if (options.check_default_support) {
    const auto valid = Contract::validate(ctx, args, attrs, true);
    if (!valid) throw std::runtime_error("invalid_domain_case: " + valid.reason);
  }
  if (!options.explicit_provider && (!options.provider.empty() || options.check_default_support)) {
    auto qualified = registry.can_prepare<Contract>(ctx, args, attrs, policy);
    if (!qualified) {
      // Capture only rejected metadata, never addresses, contents or device state.
      NotQualified rejection_info(qualified.reason);
      Contract::visit_tensors(args, [&](const char *name, const Tensor &t, std::string_view) {
        rejection_info.describe(name, t);
      });
      throw rejection_info;
    }
  }
  try {
    const auto invoke = [&](auto &&call) {
      if (!options.elapsed_us) {
        call();
        return;
      }
      session.synchronize();
      const auto start = std::chrono::steady_clock::now();
      call();
      session.synchronize();
      *options.elapsed_us = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - start).count();
    };
    if (options.functional_default) {
      session.record_provider("policy_default");
      invoke([&] { call_default(ctx); });
    } else {
      auto plan = registry.prepare<Contract>(ctx, args, attrs, policy);
      session.record_provider(plan.provider_id());
      invoke([&] { plan.call(ctx, args); });
    }
  } catch (const std::invalid_argument &error) {
    throw std::runtime_error(std::string("domain_rejected: ") + error.what());
  }
}
using SessionFactory = std::unique_ptr<Session> (*)(int);
struct RunnerDescriptor {
  const char *id;
  const char *device;
  const char *header;
  SessionFactory factory;
  const char *target;
  std::vector<std::string> formats;
  Device::Type device_type;
};
struct SuiteCase {
  std::string id, format;
  std::function<void(const sdk::Registry &, Session &, const RunnerOptions &)> invoke;
  std::string source_device = "cpu", case_hash;
  std::function<std::vector<std::string>(const sdk::Registry &, Device::Type)> providers;
  bool required = true;
  std::string contract_key;
  bool rejection = false;
  bool dtype_probe = false;
  bool domain_case = false;  // Authored case for a restricted provider domain.
};
int run_test_runner(int argc, char **argv, const std::vector<RunnerDescriptor> &,
                    const std::vector<SuiteCase> &, const std::vector<std::string> &known_devices = {},
                    const std::vector<std::pair<std::string, std::string>> &aliases = {},
                    const sdk::Registry *local_registry = nullptr);
std::unique_ptr<Session> make_cpu_session(int);
} // namespace infini::ops::testing
