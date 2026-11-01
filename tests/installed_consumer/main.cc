#include <infini/ops.h>
#include <infini/ops/testing/add_suite.h>

#include <iostream>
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
    Add::Call(av, bv, 2.0, ov);
    testing::equal_values(out, {10, 13});
    functional::add(Context(Device(Device::Type::kCpu)), av, bv, ov);
    testing::equal_values(out, {6, 8});
    std::cout << "PASS installed consumer legacy+functional\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
