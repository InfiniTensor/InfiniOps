#include "../lm/runtime/tuning.h"
#include <atomic>
#include <cstdio>
#include <fstream>
#if defined(INFINIOPS_WITH_SELECTION)
#include "../../tuning/selection.h"
#endif

namespace infini::ops {
namespace {
std::atomic<bool> implicit_selection{false};
}

void TuningManager::LoadTuningCache(const std::string &path) {
  if (path.empty()) throw std::invalid_argument("empty tuning cache path");
  // An absent file is a cold start. Legacy ordinal tables cannot safely
  // identify implementations across builds. Keep the SDK profile authoritative.
  std::ifstream old(path, std::ios::binary);
  if (old && old.peek() != std::ifstream::traits_type::eof())
    std::fputs("InfiniOps: ignoring legacy cache contents. Use a verified SDK tuning profile.\n", stderr);
  implicit_selection.store(true, std::memory_order_release);
}

bool TuningManager::IsEnabled() const {
  if (implicit_selection.load(std::memory_order_acquire)) return true;
#if defined(INFINIOPS_WITH_SELECTION)
  return selection::enabled();
#else
  return false;
#endif
}
} // namespace infini::ops
