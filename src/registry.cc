#include <infini/ops/contracts/add.h>

namespace infini::ops::sdk {
void register_assembled_providers(Registry &);
const Registry &global_registry() {
  static const auto registry = [] {
    auto result = std::make_unique<Registry>();
    register_assembled_providers(*result);
    result->set_default<contracts::Add>("builtin.cpu.add.f32");
    result->freeze();
    return result;
  }();
  return *registry;
}
} // namespace infini::ops::sdk
