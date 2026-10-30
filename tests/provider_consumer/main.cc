#include <infini/ops/testing/add_suite.h>

#include <iostream>
namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}
int main() {
  try {
    infini::ops::sdk::Registry registry;
    infini::ops::sdk::register_assembled_providers(registry);
    registry.freeze();
    const auto providers = registry.provider_ids<infini::ops::contracts::Add>();
    infini::ops::testing::require(providers.size() == 1,
                                  "external package must contain one provider");
    infini::ops::testing::run_add_suite(registry, providers.front());
    // The executable has its own assembly function with the same C++ name as
    // the host library. Its registry must not replace the host's assembly on
    // ELF, where default-visible symbols may otherwise be interposed.
    using namespace infini::ops;
    const auto &global = sdk::global_registry();
    testing::require(global.provider_ids<contracts::Add>() ==
                         std::vector<std::string>{"builtin.cpu.add.f32"},
                     "custom assembly replaced the host provider registry");
    std::vector<float> a{2, 3}, b{4, 5}, out(2);
    auto av = testing::tensor(a, {2}, {1}), bv = testing::tensor(b, {2}, {1});
    auto ov = testing::tensor(out, {2}, {1});
    functional::add(Context(Device(Device::Type::kCpu)), av, bv, ov);
    testing::equal_values(out, {6, 8});
    testing::require(registry.provider_ids<contracts::Add>() == providers,
                     "global initialization modified the custom registry");
    testing::run_add_suite(registry, providers.front());
    std::cout << "PASS installed provider SDK mixed custom+global registry\n";
    std::cout << "PASS installed provider SDK shared suite\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
