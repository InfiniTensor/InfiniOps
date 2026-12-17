#ifndef INFINI_OPS_BASE_HC_UP_GATE_H_
#define INFINI_OPS_BASE_HC_UP_GATE_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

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
           Tensor mixed_out, Tensor inject_out) {
    if (!hidden_size || !hc_count ||
        hc_count > std::numeric_limits<size_t>::max() / hidden_size ||
        !down.ndim())
      throw std::invalid_argument("Invalid HC dimensions");
    if (down.ndim() < 2 || !down.size(-1) || !mixed_out.ndim() ||
        !inject_out.ndim() || inject_logits.ndim() < 2)
      throw std::invalid_argument("HcUpGate requires nonempty row widths");
    rows_ = down.numel() / down.size(-1);
    hidden_size_ = hidden_size;
    hc_count_ = hc_count;
    lowrank_ = down.size(-1);
    down_row_stride_ = down.stride(-2);
    inject_row_stride_ = inject_logits.stride(-2);
    dtype_ = down.dtype();
    // Activations keep their [.., rows, features] shape; the kernel indexes
    // flattened rows, so the row stride must be uniform over the leading dims.
    if (!(down.ndim() >= 2 && weight.ndim() == 2 && normed.ndim() >= 2))
      throw std::invalid_argument("hc_up_gate: invalid down");
    if (!(weight.size(0) == hc_count * hidden_size &&
          weight.size(1) == lowrank_))
      throw std::invalid_argument("hc_up_gate: invalid weight");
    if (!(normed.numel() == rows_ * hc_count * hidden_size))
      throw std::invalid_argument("hc_up_gate: invalid normed");
    if (!(mixed_out.numel() == rows_ * hidden_size))
      throw std::invalid_argument("hc_up_gate: invalid mixed_out");
    if (!(inject_logits.numel() == rows_ * hc_count))
      throw std::invalid_argument("hc_up_gate: invalid inject_logits");
    if (!(inject_out.numel() == rows_ * hc_count))
      throw std::invalid_argument("hc_up_gate: invalid inject_out");
    if (!(normed.size(-1) == hc_count * hidden_size &&
          mixed_out.size(-1) == hidden_size &&
          inject_logits.size(-1) == hc_count &&
          inject_out.size(-1) == hc_count))
      throw std::invalid_argument("hc_up_gate: invalid normed");
    for (const auto& view : {down, inject_logits}) {
      if (!(view.stride(-1) == 1))
        throw std::invalid_argument("hc_up_gate: invalid view");
      for (size_t dim = 0; dim + 2 < view.ndim(); ++dim) {
        if (!(view.size(dim) == 1 ||
              view.stride(dim) == view.size(dim + 1) * view.stride(dim + 1)))
          throw std::invalid_argument("hc_up_gate: invalid view");
      }
    }
    if (!(down.dtype() == weight.dtype() && down.dtype() == normed.dtype() &&
          down.dtype() == inject_logits.dtype() &&
          down.dtype() == mixed_out.dtype() &&
          down.dtype() == inject_out.dtype()))
      throw std::invalid_argument("hc_up_gate: invalid down");
    if (!(lowrank_ % 8 == 0))
      throw std::invalid_argument("hc_up_gate: lowrank must be divisible by 8");
    if (!(hc_count <= 8))
      throw std::invalid_argument("hc_up_gate: at most 8 HC groups supported");
    for (const auto& tensor :
         {down, weight, normed, inject_logits, mixed_out, inject_out}) {
      if (!(tensor.device() == down.device()))
        throw std::invalid_argument("hc_up_gate: invalid tensor");
    }
    for (const auto& tensor : {weight, normed, mixed_out, inject_out}) {
      if (!(tensor.IsContiguous()))
        throw std::invalid_argument("hc_up_gate: invalid tensor");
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
