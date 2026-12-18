#include "base/hygon_moe_policy.h"

namespace infini::ops::hygon_moe {
bool HasGroupedCapture() {
#ifdef WITH_HYGON_TRITON_MOE
  return true;
#else
  return false;
#endif
}
}  // namespace infini::ops::hygon_moe
