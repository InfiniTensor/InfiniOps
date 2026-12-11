#include <infini/ops/build_config.h>
#if INFINIOPS_ENABLE_LEGACY
#include <infini/ops.h>
#endif
#include <infini/ops/testing/add_suite.h>

#include <iostream>
#include <string_view>
#if defined(INFINIOPS_EXPECT_LM_COMPAT_MODE)
static_assert(INFINIOPS_ENABLE_LM_COMPAT == INFINIOPS_EXPECT_LM_COMPAT_MODE,
              "Installed compatibility protocol differs from the built SDK");
#endif

int main() {
  try {
    using namespace infini::ops;
    const auto &registry = sdk::global_registry();
    for (const auto &id : registry.provider_ids<contracts::Add>())
      testing::run_add_suite(registry, id);
    std::vector<float> a{2, 3}, b{4, 5}, out(2);
    auto av = testing::tensor(a, {2}, {1}), bv = testing::tensor(b, {2}, {1});
    auto ov = testing::tensor(out, {2}, {1});
#if INFINIOPS_ENABLE_LEGACY
    Add::Call(av, bv, 2.0, ov);
    testing::equal_values(out, {10, 13});
#endif
    const Context context{Device(Device::Type::kCpu)};
    const functional::AddArgs args{av, bv, ov};
    const auto supported = functional::can_prepare_add(context, args);
    const auto missing = functional::can_prepare_add(context, args, {}, {"absent-provider"});
    const auto wrong_shape = testing::tensor(out, {1}, {1});
    const auto invalid = functional::can_prepare_add(context, {av, bv, wrong_shape});
    if (!supported || missing || missing.reason.empty() || invalid || invalid.reason.empty()) {
      std::cerr << "Capability query did not preserve validation and provider selection\n";
      return 1;
    }
    functional::add(context, av, bv, ov);
    testing::equal_values(out, {6, 8});
#if INFINIOPS_ENABLE_LM_COMPAT
    static_assert(std::string_view(contracts::Add::id) == contracts::AddV2::id);
    static_assert(std::string_view(contracts::Add::key) != contracts::AddV2::key);
    if (!functional::can_prepare_add_v2(context, {av, bv, ov}, {3.0}))
      return 1;
    auto prepared = functional::prepare_add_v2(context, av, bv, ov, {3.0});
    prepared.run(context, {av, bv, ov});
    testing::equal_values(out, {14, 18});
#endif
#if INFINIOPS_ENABLE_LEGACY
    std::cout << "PASS installed consumer legacy+functional\n";
#else
    std::cout << "PASS installed consumer functional\n";
#endif
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
