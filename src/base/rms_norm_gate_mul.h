#ifndef INFINI_OPS_BASE_RMS_NORM_GATE_MUL_H_
#define INFINI_OPS_BASE_RMS_NORM_GATE_MUL_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// out = rmsnorm(x, weight, eps) * act(gate), where act is sigmoid when
// `sigmoid_gate` is true and silu otherwise. Removes the separate activation
// and multiply launches behind every gated norm tail.
class RmsNormGateMul : public Operator<RmsNormGateMul> {
 public:
  // `gate` is a [groups, heads, dim] view whose last stride is 1; its group
  // and head strides may be arbitrary (the gate is usually a slice of a wider
  // projection). `input` and `out` are the matching [groups * heads, dim]
  // rows and must be contiguous. The 1-D weight may be strided.
  RmsNormGateMul(const Tensor input, const Tensor weight, const Tensor gate,
                 float eps, bool sigmoid_gate, Tensor out)
      : gate_group_stride_{gate.stride(0)},
        gate_head_stride_{gate.stride(1)},
        heads_{gate.size(1)} {
    assert(input.ndim() == 2 && gate.ndim() == 3 && out.ndim() == 2);
    assert(input.size(0) == gate.size(0) * gate.size(1));
    assert(input.size(1) == gate.size(2));
    assert(input.shape() == out.shape() && input.IsContiguous() &&
           out.IsContiguous());
    assert(gate.stride(2) == 1);
    assert(weight.ndim() == 1 && weight.size(0) == input.size(1));
    assert(input.dtype() == gate.dtype() && input.dtype() == out.dtype());
    for (const auto& tensor : {input, weight, gate, out}) {
      assert(tensor.device() == input.device());
    }
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor gate, float eps, bool sigmoid_gate,
                          Tensor out) const = 0;

 protected:
  int64_t gate_group_stride_{0};
  int64_t gate_head_stride_{0};
  size_t heads_{0};
};

}  // namespace infini::ops
#endif
