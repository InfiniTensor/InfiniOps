#ifndef INFINI_OPS_BASE_INTERNAL_GATE_UP_SWIGLU_H_
#define INFINI_OPS_BASE_INTERNAL_GATE_UP_SWIGLU_H_

#include "operator.h"

namespace infini::ops::internal {

// The caller owns this optional, immutable execution layout for slot 1.
// Reserve a full BF16 payload plus one 64-byte flag row per 8 channels.
// Preparation happens after loading and outside graph capture.
#define INFINI_OPS_PACKED_GATE_UP 1
struct PackedGateUp {
  static constexpr size_t kReduction = 8192;
  static constexpr size_t kStride = 2 * kReduction + 8;
  static void Prepare(Tensor source, Tensor storage, void* stream);
};

// Project with packed `[gate, up]` weights and apply SwiGLU to the result.
class GateUpSwiglu : public Operator<GateUpSwiglu> {
 public:
  GateUpSwiglu(const Tensor input, const Tensor weight, Tensor out) {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          Tensor out) const = 0;
};

}  // namespace infini::ops::internal

#endif
