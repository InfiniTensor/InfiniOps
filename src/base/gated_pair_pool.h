#pragma once
#include <climits>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Custom, following SGLang's DeepseekV41Compressor.pool_pairs math. Each
// slot occurs in only one contiguous run, positions increase by one; slot
// -1 is trailing padding. Only odd positions produce rows. If a run starts
// odd, state[slot,0:2,:] must contain the preceding value and gate.
// All inputs and outputs are contiguous, and writable storage is disjoint.
class GatedPairPool : public Operator<GatedPairPool> {
 public:
  GatedPairPool(const Tensor values, const Tensor gates, const Tensor slots,
                const Tensor positions, Tensor state, Tensor out) {
    if (values.ndim() != 2 || !values.size(1) || values.size(1) > INT_MAX ||
        values.size(0) > INT_MAX || values.dtype() != DataType::kFloat32 ||
        gates.dtype() != values.dtype() || gates.shape() != values.shape() ||
        out.dtype() != values.dtype() || out.shape() != values.shape() ||
        slots.ndim() != 1 || slots.size(0) != values.size(0) ||
        positions.shape() != slots.shape() ||
        slots.dtype() != DataType::kInt32 ||
        positions.dtype() != slots.dtype() || state.ndim() != 3 ||
        !state.size(0) || state.size(0) > INT_MAX || state.size(1) != 2 ||
        state.size(2) != values.size(1) || state.dtype() != values.dtype())
      throw std::invalid_argument(
          "GatedPairPool expects FP32 [T,D] values, gates and output, I32 [T] "
          "slots and positions, FP32 [S,2,D] state");
    for (const auto& t : {values, gates, slots, positions, state, out}) {
      if (!t.IsContiguous() || t.device() != values.device())
        throw std::invalid_argument(
            "GatedPairPool requires contiguous tensors on one device");
    }
  }

  virtual void operator()(const Tensor values, const Tensor gates,
                          const Tensor slots, const Tensor positions,
                          Tensor state, Tensor out) const = 0;
};
}  // namespace infini::ops
