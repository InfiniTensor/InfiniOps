#ifndef INFINI_OPS_BASE_HC_UP_GATE_H_
#define INFINI_OPS_BASE_HC_UP_GATE_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Hyper-connection "up projection + block gate" in one launch:
//   act[k]            = silu(down[row, k])                     (bf16 rounding)
//   up[g*H + j]       = sum_k act[k] * weight[g*H + j, k]
//   mixed[row, j]     = (1/hc) * sum_g bf16(sigmoid(up[g*H+j])) * normed[row,
//   g*H+j] inject[row, g]    = bf16(2 * sigmoid(inject_logits[row, g]))
// `weight` is the native [out, in] = [hc*H, lowrank] matrix of the up
// projection. `down` and `inject_logits` may be column slices of a wider
// merged projection, so only their last axis must have unit stride.
// The silu expression matches SiluKernel, so `act` is bit-identical to the
// separate-kernel path; only the dot-product order changes.
class HcUpGate : public Operator<HcUpGate> {
 public:
  HcUpGate(const Tensor down, const Tensor weight, const Tensor normed,
           const Tensor inject_logits, size_t hidden_size, size_t hc_count,
           Tensor mixed_out, Tensor inject_out)
      : rows_{down.numel() / down.size(-1)},
        hidden_size_{hidden_size},
        hc_count_{hc_count},
        lowrank_{down.size(-1)},
        down_row_stride_{down.stride(-2)},
        inject_row_stride_{inject_logits.stride(-2)},
        dtype_{down.dtype()} {
    // Activations keep their [.., rows, features] shape; the kernel indexes
    // flattened rows, so the row stride must be uniform over the leading dims.
    assert(down.ndim() >= 2 && weight.ndim() == 2 && normed.ndim() >= 2);
    assert(weight.size(0) == hc_count * hidden_size &&
           weight.size(1) == lowrank_);
    assert(normed.numel() == rows_ * hc_count * hidden_size);
    assert(mixed_out.numel() == rows_ * hidden_size);
    assert(inject_logits.numel() == rows_ * hc_count);
    assert(inject_out.numel() == rows_ * hc_count);
    assert(normed.size(-1) == hc_count * hidden_size &&
           mixed_out.size(-1) == hidden_size &&
           inject_logits.size(-1) == hc_count &&
           inject_out.size(-1) == hc_count);
    for (const auto& view : {down, inject_logits}) {
      assert(view.stride(-1) == 1);
      for (size_t dim = 0; dim + 2 < view.ndim(); ++dim) {
        assert(view.size(dim) == 1 ||
               view.stride(dim) == view.size(dim + 1) * view.stride(dim + 1));
      }
    }
    assert(down.dtype() == weight.dtype() && down.dtype() == normed.dtype() &&
           down.dtype() == inject_logits.dtype() &&
           down.dtype() == mixed_out.dtype() &&
           down.dtype() == inject_out.dtype());
    assert(lowrank_ % 8 == 0 &&
           "HcUpGate requires a 16-byte aligned contraction");
    assert(hc_count <= 8 && "HcUpGate keeps one dot per group in registers");
    for (const auto& tensor :
         {down, weight, normed, inject_logits, mixed_out, inject_out}) {
      assert(tensor.device() == down.device());
    }
    for (const auto& tensor : {weight, normed, mixed_out, inject_out}) {
      assert(tensor.IsContiguous() &&
             "HcUpGate requires contiguous weight/normed/outputs");
    }
  }

  virtual void operator()(const Tensor down, const Tensor weight,
                          const Tensor normed, const Tensor inject_logits,
                          size_t hidden_size, size_t hc_count, Tensor mixed_out,
                          Tensor inject_out) const = 0;

 protected:
  size_t rows_{0};
  size_t hidden_size_{0};
  size_t hc_count_{0};
  size_t lowrank_{0};
  size_t down_row_stride_{0};
  size_t inject_row_stride_{0};
  DataType dtype_;
};

}  // namespace infini::ops
#endif
