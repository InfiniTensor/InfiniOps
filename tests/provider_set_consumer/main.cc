#include <infini/ops/contracts/add.h>
#include <infini/ops/testing/add_suite.h>
#include <iostream>

int main() {
  try {
    using namespace infini::ops;
    const auto &registry = sdk::global_registry();
    const std::vector<std::string> expected{
        "cpu.native.add", "fixture.cpu.add.view_a", "fixture.cpu.add.view_b"};
    testing::require(registry.frozen(), "global registry was not frozen");
    testing::require(registry.provider_ids<contracts::Add>() == expected,
                     "provider set runtime inventory differs");
    testing::require(registry.registered_provider_count() == expected.size(),
                     "unexpected descriptor outside provider set inventory");
    for (const auto &id : expected)
      testing::run_add_suite(registry, id);
    std::vector<float> a{1, 2}, b{3, 4}, out(2);
    auto av = testing::tensor(a, {2}, {1});
    auto bv = testing::tensor(b, {2}, {1});
    auto ov = testing::tensor(out, {2}, {1});
    const Context ctx{Device(Device::Type::kCpu)};
    functional::add(ctx, av, bv, ov, {2.0});
    testing::equal_values(out, {7, 10});
    auto plan = functional::prepare_add(ctx, av, bv, ov);
    testing::require(plan.provider_id() == "cpu.native.add",
                     "provider set changed the production default");
    testing::require(&registry == &sdk::global_registry(), "global registry changed");
    std::cout << "PASS installed provider set descriptors=3 shared_cases=12 default_unchanged=true\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
