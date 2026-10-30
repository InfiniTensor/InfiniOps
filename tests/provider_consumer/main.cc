#include <infini/ops/testing/add_suite.h>
#include <iostream>
namespace infini::ops::sdk {
void register_assembled_providers(Registry &);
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
    std::cout << "PASS installed provider SDK shared suite\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
