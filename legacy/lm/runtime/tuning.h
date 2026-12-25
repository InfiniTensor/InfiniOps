#pragma once
#include <infini/ops/provider_sdk.h>

namespace infini::ops {
// Source compatibility for consumers requesting implicit selection. The SDK
// owns the profile and its lifetime. There is no second tuning database.
class TuningManager {
public:
  static TuningManager &Instance() {
    static TuningManager manager;
    return manager;
  }
  INFINIOPS_API bool IsEnabled() const;
  // An explicit host request takes precedence over subsequent runtime setup.
  INFINIOPS_API void LoadTuningCache(const std::string &path);
  void InitializeFromEnvironment() { (void)IsEnabled(); }

private:
  TuningManager() = default;
  TuningManager(const TuningManager &) = delete;
  TuningManager &operator=(const TuningManager &) = delete;
};
} // namespace infini::ops
