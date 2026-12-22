// Same installed public API source for the fixed old SDK and its replacement.
// This checks observable object configuration semantics, not numerical or
// performance qualification of the complete operator support domain.
#include <infini/ops.h>

#ifdef INFINIOPS_TEST_CUDA
#include "lm_nvidia_fixture.h"
#endif

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infini::ops;

namespace {
void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Cases {
  int passed = 0, failed = 0;
  template <class Function> void run(const char *name, Function function) {
    std::cout << "RUN " << name << std::endl;
    try {
      function();
      ++passed;
      std::cout << "PASS " << name << std::endl;
    } catch (const std::exception &error) {
      ++failed;
      std::cerr << "FAIL " << name << ": " << error.what() << std::endl;
    }
  }
};

struct Ledger {
  int clones = 0;
  std::vector<std::weak_ptr<int>> owners;
  std::size_t live() const {
    return std::count_if(owners.begin(), owners.end(),
                         [](const auto &owner) { return !owner.expired(); });
  }
};
enum class CloneAction { Copy, Throw, Null };

struct TraceConfig : Config {
  std::shared_ptr<Ledger> ledger;
  CloneAction action;
  std::shared_ptr<int> owned;
  explicit TraceConfig(std::shared_ptr<Ledger> value,
                       CloneAction behavior = CloneAction::Copy)
      : ledger(std::move(value)), action(behavior) {}
  std::unique_ptr<Config> Clone() const override {
    ++ledger->clones;
    if (action == CloneAction::Throw)
      throw std::runtime_error("config Clone sentinel");
    if (action == CloneAction::Null)
      return {};
    auto result = std::make_unique<TraceConfig>(*this);
    result->owned = std::make_shared<int>(ledger->clones);
    ledger->owners.push_back(result->owned);
    return result;
  }
};

struct ThrowingQueryConfig : Config {
  bool requires_config_aware_provider() const override {
    throw std::invalid_argument("configuration query sentinel");
  }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<ThrowingQueryConfig>(*this);
  }
};

template <class Function> void clone_throws(Function function) {
  try {
    function();
  } catch (const std::runtime_error &error) {
    check(std::string(error.what()) == "config Clone sentinel",
          "wrong configuration failure origin");
    return;
  }
  throw std::runtime_error("throwing Clone unexpectedly accepted");
}

struct HostAdd {
  std::vector<float> a{1, 2, 3}, b{4, 5, 6}, output{-99, -99, -99};
  Tensor x{a.data(), {3}, DataType::kFloat32, Device(Device::Type::kCpu)};
  Tensor y{b.data(), {3}, DataType::kFloat32, Device(Device::Type::kCpu)};
  Tensor z{output.data(), {3}, DataType::kFloat32, Device(Device::Type::kCpu)};
  Handle handle;
  void check_output() const {
    check(output == std::vector<float>({5, 7, 9}), "Add result differs");
  }
  void execute(Operator<Add> &instance) {
    std::fill(output.begin(), output.end(), -99);
    instance(handle, x, y, z);
    check_output();
  }
};

void cpu_cases(Cases &cases) {
#if __has_include(<infini/ops/compat/generated.h>)
  cases.run("default_and_explicit_slot_cache_identity", [] {
    const auto original = RmsNorm::DefaultConfig(Device::Type::kCpu);
    auto pinned = original;
    pinned.set_implementation_index(original.implementation_index());
    check(original.is_product_default() && original.Clone()->is_product_default() &&
              !pinned.is_product_default() && !Config{}.is_product_default(),
          "lost selection intent on clone or explicit slot");
    check(!(compat::legacy_configuration_key<RmsNorm>(original) ==
            compat::legacy_configuration_key<RmsNorm>(pinned)) &&
              !(compat::configuration_key(original) == compat::configuration_key(pinned)),
          "explicit slot can reuse a tuned default");
  });
#endif
  cases.run("can_make_never_clones_configuration", [] {
    HostAdd values;
    auto ledger = std::make_shared<Ledger>();
    TraceConfig config(ledger, CloneAction::Throw);
    config.set_implementation_index(0);
    check(Add::CanMake(config, values.x, values.y, values.z),
          "CanMake rejected eligible metadata");
    check(ledger->clones == 0, "CanMake cloned configuration");
  });
  cases.run("can_make_propagates_configuration_query_exception", [] {
    HostAdd values;
    ThrowingQueryConfig config;
    config.set_implementation_index(0);
    try {
      Add::CanMake(config, values.x, values.y, values.z);
    } catch (const std::invalid_argument &error) {
      check(std::string(error.what()) == "configuration query sentinel",
            "wrong metadata-query exception origin");
      return;
    }
    throw std::runtime_error("CanMake swallowed configuration query exception");
  });
  cases.run("make_clones_once_and_execution_does_not_clone", [] {
    HostAdd values;
    auto ledger = std::make_shared<Ledger>();
    std::unique_ptr<Operator<Add>> instance;
    {
      TraceConfig config(ledger);
      config.set_implementation_index(0);
      instance = Add::Make(config, values.x, values.y, values.z);
    }
    check(ledger->clones == 1, "Make must call Clone exactly once");
    check(ledger->live() == 1, "Make must retain exactly one clone owner");
    values.execute(*instance);
    values.execute(*instance);
    check(ledger->clones == 1, "prepared execution cloned configuration");
    instance.reset();
    check(ledger->live() == 0, "configuration outlived its prepared object");
  });
  cases.run("make_clone_failure_has_no_retry", [] {
    HostAdd values;
    auto ledger = std::make_shared<Ledger>();
    TraceConfig config(ledger, CloneAction::Throw);
    config.set_implementation_index(0);
    clone_throws([&] { Add::Make(config, values.x, values.y, values.z); });
    check(ledger->clones == 1 && ledger->live() == 0,
          "Make retried or retained a failed clone");
    auto instance = Add::Make(values.x, values.y, values.z);
    values.execute(*instance);
  });
  cases.run("set_config_releases_previous_owner_immediately", [] {
    HostAdd values;
    auto before = std::make_shared<Ledger>();
    TraceConfig initial(before);
    initial.set_implementation_index(0);
    auto instance = Add::Make(initial, values.x, values.y, values.z);
    auto after = std::make_shared<Ledger>();
    {
      TraceConfig replacement(after);
      replacement.set_implementation_index(54321);
      instance->set_config(replacement);
    }
    check(before->live() == 0, "setter retained the previous native config");
    check(after->clones == 1 && after->live() == 1,
          "setter must retain its sole Clone after source destruction");
    values.execute(*instance);
    check(after->clones == 1, "execution recloned configuration");
    instance.reset();
    check(after->live() == 0, "setter clone leaked after object destruction");
  });
  cases.run("throwing_set_config_preserves_previous_owner", [] {
    HostAdd values;
    auto before = std::make_shared<Ledger>();
    TraceConfig initial(before);
    initial.set_implementation_index(0);
    auto instance = Add::Make(initial, values.x, values.y, values.z);
    const auto owners_before = before->live();
    check(owners_before > 0, "Make retained no configuration owner");
    auto failed = std::make_shared<Ledger>();
    TraceConfig replacement(failed, CloneAction::Throw);
    clone_throws([&] { instance->set_config(replacement); });
    check(failed->clones == 1, "setter retried a failed Clone");
    check(before->live() == owners_before,
          "failed setter changed previous owner lifetime");
    values.execute(*instance);
  });
  cases.run("null_set_config_clears_previous_owner", [] {
    HostAdd values;
    auto before = std::make_shared<Ledger>();
    TraceConfig initial(before);
    initial.set_implementation_index(0);
    auto instance = Add::Make(initial, values.x, values.y, values.z);
    auto cleared = std::make_shared<Ledger>();
    TraceConfig replacement(cleared, CloneAction::Null);
    instance->set_config(replacement);
    check(cleared->clones == 1 && before->live() == 0,
          "null Clone must clear the previous native owner immediately");
    values.execute(*instance);
  });
  cases.run("set_config_does_not_reselect_or_requalify_provider", [] {
    HostAdd values;
    auto instance = Add::Make(values.x, values.y, values.z);
    GemmConfig unrelated(GemmConfig::Fp32Precision::FullFp32);
    unrelated.set_implementation_index(0);
    check(!Add::CanMake(unrelated, values.x, values.y, values.z),
          "negative control must fail construction qualification");
    unrelated.set_implementation_index(54321);
    instance->set_config(unrelated);
    values.execute(*instance);
  });
  cases.run("static_call_clones_on_miss_only", [] {
    HostAdd values;
    Add::clear_cache();
    auto ledger = std::make_shared<Ledger>();
    TraceConfig config(ledger);
    config.set_implementation_index(0);
    Add::Call(values.handle, config, values.x, values.y, values.z);
    values.check_output();
    check(ledger->clones == 1 && ledger->live() == 1,
          "cold Call must clone configuration exactly once");
    Add::Call(values.handle, config, values.x, values.y, values.z);
    values.check_output();
    check(ledger->clones == 1, "hot Call cloned configuration");
    Add::clear_cache();
    Add::Call(values.handle, Add::DefaultConfig(Device::Type::kCpu), values.x,
              values.y, values.z);
    check(ledger->live() == 0, "invalidated cached configuration leaked");
  });
}

#ifdef INFINIOPS_TEST_CUDA
using Precision = GemmConfig::Fp32Precision;
struct PrecisionClone : GemmConfig {
  Precision clone_precision;
  std::shared_ptr<Ledger> ledger;
  CloneAction action;
  std::shared_ptr<int> owned;
  PrecisionClone(Precision input, Precision output, std::shared_ptr<Ledger> log,
                 CloneAction behavior = CloneAction::Copy)
      : GemmConfig(input), clone_precision(output), ledger(std::move(log)),
        action(behavior) {}
  std::unique_ptr<Config> Clone() const override {
    ++ledger->clones;
    if (action == CloneAction::Throw)
      throw std::runtime_error("config Clone sentinel");
    if (action == CloneAction::Null)
      return {};
    auto result = std::make_unique<PrecisionClone>(clone_precision,
                                                   clone_precision, ledger);
    result->set_implementation_index(implementation_index());
    result->owned = std::make_shared<int>(ledger->clones);
    ledger->owners.push_back(result->owned);
    return result;
  }
};

struct HalfGemm {
  lm_nvidia_test::Stream stream;
  lm_nvidia_test::Buffer<__half> a{stream, std::vector<float>{1, 2, 3, 4}};
  lm_nvidia_test::Buffer<__half> b{stream, std::vector<float>{5, 6, 7, 8}};
  lm_nvidia_test::Buffer<__half> output{stream, 4};
  Tensor x = a.view({2, 2}), y = b.view({2, 2}), z = output.view({2, 2});
  Handle handle;
  HalfGemm() { handle.set_stream(stream.value); }
  auto make() { return Gemm::Make(x, y, z); }
  void execute(Operator<Gemm> &instance, bool full = false) {
    output.poison();
    if (full)
      instance(handle, x, y, std::nullopt, 1.0f, 0.0f, 0, 0, z);
    else
      instance(handle, x, y, z);
  }
  void expect_values() {
    lm_nvidia_test::compare(output.download_floats(),
                            std::vector<float>{19, 22, 43, 50}, "half GEMM", 0,
                            0);
  }
  void expect_full_rejection(Operator<Gemm> &instance, bool full = false,
                             bool no_handle = false) {
    try {
      if (no_handle) {
        output.poison();
        instance.set_stream(stream.value);
        static_cast<const Operator<Gemm> &>(instance)(x, y, z);
      } else {
        execute(instance, full);
      }
    } catch (const std::invalid_argument &error) {
      check(std::string(error.what()) ==
                "FullFp32 GEMM requires float32 A, B, and output",
            std::string("wrong FullFp32 rejection origin: ") + error.what());
      for (float value : output.download_floats())
        check(std::isnan(value), "rejected GEMM modified output");
      return;
    }
    throw std::runtime_error("live FullFp32 configuration was ignored");
  }
};

struct ChangedTopkClone : TopkSoftmaxConfig {
  std::shared_ptr<Ledger> ledger;
  explicit ChangedTopkClone(std::shared_ptr<Ledger> log)
      : TopkSoftmaxConfig(0.0f, 0.0f), ledger(std::move(log)) {}
  std::unique_ptr<Config> Clone() const override {
    ++ledger->clones;
    auto result = std::make_unique<TopkSoftmaxConfig>(1.0f, 0.0f);
    result->set_implementation_index(implementation_index());
    return result;
  }
};

void gpu_cases(Cases &cases) {
  lm_nvidia_test::cuda_check(cudaSetDevice(0), "select CUDA device");
  cases.run("gpu_live_config_full_short_rejection_and_restore", [] {
    HalfGemm values;
    auto instance = values.make();
    values.execute(*instance);
    values.expect_values();
    GemmConfig full(Precision::FullFp32);
    full.set_implementation_index(54321);
    instance->set_config(full);
    values.expect_full_rejection(*instance);
    values.expect_full_rejection(*instance, true);
    values.expect_full_rejection(*instance, false, true);
    GemmConfig fast(Precision::DefaultFast);
    fast.set_implementation_index(54321);
    instance->set_config(fast);
    values.execute(*instance, true);
    values.expect_values();
  });
  cases.run("gpu_setter_uses_clone_dynamic_value_and_owns_it", [] {
    HalfGemm values;
    auto instance = values.make();
    auto ledger = std::make_shared<Ledger>();
    {
      PrecisionClone config(Precision::DefaultFast, Precision::FullFp32,
                            ledger);
      instance->set_config(config);
    }
    check(ledger->clones == 1 && ledger->live() == 1,
          "setter must own the Clone after caller destruction");
    values.expect_full_rejection(*instance);
    check(ledger->clones == 1, "execution must not re-clone the saved config");
    instance.reset();
    check(ledger->live() == 0, "GEMM config owner leaked");
  });
  cases.run("gpu_throwing_setter_preserves_full_and_null_restores_default", [] {
    HalfGemm values;
    auto instance = values.make();
    auto ledger = std::make_shared<Ledger>();
    PrecisionClone full(Precision::FullFp32, Precision::FullFp32, ledger);
    instance->set_config(full);
    auto failed = std::make_shared<Ledger>();
    PrecisionClone throwing(Precision::DefaultFast, Precision::DefaultFast,
                            failed, CloneAction::Throw);
    clone_throws([&] { instance->set_config(throwing); });
    check(ledger->live() == 1 && failed->clones == 1,
          "Clone failure changed saved config ownership");
    values.expect_full_rejection(*instance);
    auto cleared = std::make_shared<Ledger>();
    PrecisionClone empty(Precision::FullFp32, Precision::FullFp32, cleared,
                         CloneAction::Null);
    instance->set_config(empty);
    check(ledger->live() == 0 && cleared->clones == 1,
          "null Clone did not clear saved config immediately");
    values.execute(*instance);
    values.expect_values();
  });
  cases.run("gpu_make_qualifies_source_then_clones_once", [] {
    HalfGemm values;
    auto ledger = std::make_shared<Ledger>();
    PrecisionClone config(Precision::DefaultFast, Precision::FullFp32, ledger);
    config.set_implementation_index(0);
    check(Gemm::CanMake(config, values.x, values.y, values.z),
          "CanMake must qualify the source configuration");
    check(ledger->clones == 0, "CanMake cloned the configuration");
    auto instance = Gemm::Make(config, values.x, values.y, values.z);
    check(ledger->clones == 1, "Make must Clone once after selection");
    values.expect_full_rejection(*instance);
  });
  cases.run("gpu_instance_setter_does_not_modify_other_instance_or_call", [] {
    HalfGemm values;
    Gemm::clear_cache();
    Gemm::Call(values.handle, Gemm::DefaultConfig(Device::Type::kNvidia),
               values.x, values.y, values.z);
    values.expect_values();
    auto first = values.make(), second = values.make();
    GemmConfig full(Precision::FullFp32);
    first->set_config(full);
    values.expect_full_rejection(*first);
    values.execute(*second);
    values.expect_values();
    Gemm::Call(values.handle, Gemm::DefaultConfig(Device::Type::kNvidia),
               values.x, values.y, values.z);
    values.expect_values();
    values.expect_full_rejection(*first);
  });
  cases.run("gpu_constructor_config_is_not_replaced_by_clone_or_setter", [] {
    lm_nvidia_test::Stream stream;
    lm_nvidia_test::Buffer<float> input(stream, std::vector<float>{0, 1, 2, 3});
    lm_nvidia_test::Buffer<float> weights(stream, 2);
    lm_nvidia_test::Buffer<int32_t> indices(stream, 2), tokens(stream, 2);
    auto x = input.view({1, 4}), w = weights.view({1, 2});
    auto i = indices.view({1, 2}), t = tokens.view({1, 2});
    Handle handle;
    handle.set_stream(stream.value);
    auto ledger = std::make_shared<Ledger>();
    ChangedTopkClone original(ledger);
    original.set_implementation_index(0);
    auto instance = TopkSoftmax::Make(original, x, std::optional<Tensor>{},
                                      std::optional<Tensor>{}, true, w, i, t);
    check(ledger->clones == 1,
          "config-aware constructor must Clone once afterward");
    const auto execute = [&](Operator<TopkSoftmax> &op, double cap) {
      weights.poison();
      indices.poison();
      tokens.poison();
      op(handle, x, std::optional<Tensor>{}, std::optional<Tensor>{}, true, w,
         i, t);
      const double a = cap == 0 ? 3.0 : cap * std::tanh(3.0 / cap);
      const double b = cap == 0 ? 2.0 : cap * std::tanh(2.0 / cap);
      const double first = 1.0 / (1.0 + std::exp(b - a));
      lm_nvidia_test::compare(weights.download(),
                              std::vector<double>{first, 1.0 - first},
                              "constructor-owned softcap", 2e-5, 2e-5);
      lm_nvidia_test::compare(indices.download(), std::vector<int32_t>{3, 2},
                              "topk indices");
      lm_nvidia_test::compare(tokens.download(), std::vector<int32_t>{0, 1},
                              "topk token indices");
    };
    execute(*instance, 0);
    TopkSoftmaxConfig replacement(1.0f, 0.0f);
    replacement.set_implementation_index(54321);
    instance->set_config(replacement);
    execute(*instance, 0);
    replacement.set_implementation_index(0);
    auto fresh = TopkSoftmax::Make(replacement, x, std::optional<Tensor>{},
                                   std::optional<Tensor>{}, true, w, i, t);
    execute(*fresh, 1);
    execute(*instance, 0);
  });
}
#endif
} // namespace

int main(int argc, char **argv) {
  if (argc != 2 ||
      (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "gpu")) {
    std::cerr << "usage: test_lm_config_protocol cpu|gpu\n";
    return 2;
  }
  Cases cases;
  if (std::string(argv[1]) == "cpu")
    cpu_cases(cases);
  else {
#ifdef INFINIOPS_TEST_CUDA
    gpu_cases(cases);
#else
    std::cerr << "GPU mode requires INFINIOPS_TEST_CUDA\n";
    return 2;
#endif
  }
#if __has_include(<infini/ops/compat/generated.h>)
  constexpr int cpu_count = 10;
#else
  constexpr int cpu_count = 9;
#endif
  const int expected_cases = std::string(argv[1]) == "cpu" ? cpu_count : 6;
  if (cases.passed + cases.failed != expected_cases) {
    std::cerr << "FAIL unexpected configuration protocol case count: expected "
              << expected_cases << ", observed " << cases.passed + cases.failed
              << std::endl;
    return 3;
  }
  std::cout << "{\"status\":\"" << (cases.failed ? "FAIL" : "PASS")
            << "\",\"device\":\"" << argv[1] << "\",\"passed\":" << cases.passed
            << ",\"failed\":" << cases.failed
            << ",\"performance_qualified\":false}" << std::endl;
  return cases.failed ? 1 : 0;
}
