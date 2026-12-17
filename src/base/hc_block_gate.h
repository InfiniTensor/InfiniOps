#ifndef INFINI_OPS_BASE_HC_BLOCK_GATE_H_
#define INFINI_OPS_BASE_HC_BLOCK_GATE_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused hyper-connection block gating (elementwise, decode friendly):
//   mixed[..., j]    = (1 / hc) * sum_g sigmoid(up[..., g * H + j]) *
//   normed[..., g * H + j] inject[..., g]  = 2 * sigmoid(inject_logits[..., g])
// The caller pre-scales the inject projection by 1/hc when folding weights.
// `up` and `normed` are contiguous [..., hc * H]; `inject_logits` is [..., hc].
// The gate is rounded to the tensor dtype before the product so the result
// matches an unfused Sigmoid + Mul + Add chain.
class HcBlockGate : public Operator<HcBlockGate> {
 public:
  HcBlockGate(const Tensor up, const Tensor normed, const Tensor inject_logits,
              size_t hidden_size, size_t hc_count, Tensor mixed_out,
              Tensor inject_out) {
    if (!hidden_size || !hc_count ||
        hc_count > std::numeric_limits<size_t>::max() / hidden_size ||
        !up.ndim())
      throw std::invalid_argument("Invalid HC dimensions");
    rows_ = up.numel() / (hidden_size * hc_count);
    hidden_size_ = hidden_size;
    hc_count_ = hc_count;
    dtype_ = up.dtype();
    if (!(up.ndim() >= 1 && up.shape() == normed.shape()))
      throw std::invalid_argument("hc_block_gate: invalid up");
    if (!(up.size(-1) == hidden_size * hc_count))
      throw std::invalid_argument("hc_block_gate: invalid up");
    if (!(inject_logits.ndim() == up.ndim() &&
          inject_logits.size(-1) == hc_count))
      throw std::invalid_argument("hc_block_gate: invalid inject_logits");
    if (!(inject_logits.numel() == rows_ * hc_count))
      throw std::invalid_argument("hc_block_gate: invalid inject_logits");
    if (!(mixed_out.ndim() && mixed_out.size(-1) == hidden_size &&
          mixed_out.numel() == rows_ * hidden_size))
      throw std::invalid_argument("hc_block_gate: invalid mixed_out");
    if (!(inject_out.ndim() && inject_out.size(-1) == hc_count &&
          inject_out.numel() == rows_ * hc_count))
      throw std::invalid_argument("hc_block_gate: invalid inject_out");
    if (!(up.dtype() == normed.dtype() && up.dtype() == inject_logits.dtype() &&
          up.dtype() == mixed_out.dtype() && up.dtype() == inject_out.dtype()))
      throw std::invalid_argument("hc_block_gate: invalid up");
    for (const auto& tensor : {up, normed, mixed_out, inject_out}) {
      if (!(tensor.device() == up.device() && tensor.IsContiguous()))
        throw std::invalid_argument("hc_block_gate: invalid tensor");
    }
    // inject_logits may be a column slice of a wider matrix (for example the
    // tail of a merged projection); only its last axis must be unit stride.
    if (!(inject_logits.device() == up.device() &&
          inject_logits.strides().back() == 1))
      throw std::invalid_argument("hc_block_gate: invalid inject_logits");
    inject_row_stride_ =
        inject_logits.ndim() > 1
            ? static_cast<size_t>(
                  inject_logits.strides()[inject_logits.ndim() - 2])
            : hc_count;
  }

  // Scalars are part of the call signature as well, so generated Call
  // entries accept the same argument list InfiniLM submits.
  virtual void operator()(const Tensor up, const Tensor normed,
                          const Tensor inject_logits, size_t hidden_size,
                          size_t hc_count, Tensor mixed_out,
                          Tensor inject_out) const = 0;

 protected:
  size_t rows_{0};
  size_t hidden_size_{0};
  size_t hc_count_{0};
  // Distance between the first element of consecutive inject rows.
  size_t inject_row_stride_{0};
  DataType dtype_;
};

}  // namespace infini::ops
#endif
