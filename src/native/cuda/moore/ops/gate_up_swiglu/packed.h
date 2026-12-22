#ifndef INFINI_OPS_MOORE_GATE_UP_SWIGLU_PACKED_H_
#define INFINI_OPS_MOORE_GATE_UP_SWIGLU_PACKED_H_

#include "base/internal_gate_up_swiglu.h"

namespace infini::ops {

template <>
class Operator<internal::GateUpSwiglu, Device::Type::kMoore, 1>
    : public internal::GateUpSwiglu {
 public:
  Operator(Tensor input, Tensor weight, Tensor out)
      : GateUpSwiglu(input, weight, out) {}

  static bool supports(Tensor input, Tensor weight, Tensor out);
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    return 16 * internal::PackedGateUp::kReduction * 2;
  }

  void operator()(Tensor input, Tensor weight, Tensor out) const override;
};

// Explicit output in matrix-A fragment order with zero-padded channels.
template <>
class Operator<internal::GateUpSwiglu, Device::Type::kMoore, 2>
    : public Operator<internal::GateUpSwiglu, Device::Type::kMoore, 1> {
 public:
  using Base = Operator<internal::GateUpSwiglu, Device::Type::kMoore, 1>;
  using Base::Base;
  static bool supports(Tensor input, Tensor weight, Tensor out);
  void operator()(Tensor input, Tensor weight, Tensor out) const override;
};
}  // namespace infini::ops
#endif
