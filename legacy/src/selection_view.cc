#include "../lm/runtime/tuning.h"
#if defined(INFINIOPS_WITH_SELECTION)
#include "../../tuning/selection.h"
#endif

namespace infini::ops {
bool TuningManager::IsEnabled() const {
#if defined(INFINIOPS_WITH_SELECTION)
  return selection::enabled();
#else
  return false;
#endif
}
} // namespace infini::ops
