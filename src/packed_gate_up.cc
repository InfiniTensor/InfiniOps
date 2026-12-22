#ifndef INFINI_OPS_MOORE_PACKED_GATE_UP
#include <stdexcept>

#include "base/internal_gate_up_swiglu.h"
#include "base/linear.h"

namespace infini::ops::internal {
void PackedGateUp::Prepare(Tensor, Tensor, void*) {
  throw std::runtime_error("Packed gate/up layout unavailable on this backend");
}
void PackedDownConfig::Prepare(Tensor, Tensor, void*) {
  throw std::runtime_error("Packed down layout unavailable on this backend");
}
}  // namespace infini::ops::internal
#endif
