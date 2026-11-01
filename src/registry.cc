#include <infini/ops/build_config.h>
#include <infini/ops/provider_sdk.h>

namespace infini::ops::sdk {
// Each linked assembly owns these entry points. A consumer may assemble its
// own registry without interposing on this library's process-wide registry.
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
INFINIOPS_INTERNAL void apply_assembled_defaults(Registry &);
INFINIOPS_INTERNAL void register_lm_native_providers(Registry &);
const Registry &global_registry() {
  static const auto registry = [] {
    auto result = std::make_unique<Registry>();
    register_assembled_providers(*result);
    apply_assembled_defaults(*result);
#if INFINIOPS_ENABLE_LM_COMPAT
    register_lm_native_providers(*result);
#endif
    result->freeze();
    return result;
  }();
  return *registry;
}
} // namespace infini::ops::sdk
