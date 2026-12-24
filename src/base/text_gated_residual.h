#ifndef INFINI_OPS_BASE_TEXT_GATED_RESIDUAL_H_
#define INFINI_OPS_BASE_TEXT_GATED_RESIDUAL_H_

#include <cmath>
#include <optional>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// cann_ops_transformer 9.3.0.P253, ops/mhc/text_gated_residual:
// text_gated_residual(x, w_down, w_up, w_gate=None, channels=4,
//                     gamma=None, eps=1e-6) -> mixed or (mixed, inject).
// Inference only. Inputs are read-only. The caller supplies output buffers.
class TextGatedResidual : public Operator<TextGatedResidual> {
 public:
  TextGatedResidual(const Tensor x, const Tensor w_down, const Tensor w_up,
                    const std::optional<Tensor> w_gate, int64_t channels,
                    const std::optional<Tensor> gamma, float eps, Tensor mixed,
                    std::optional<Tensor> inject) {
    if (x.ndim() != 3 || !x.size(2) || channels <= 0 ||
        x.size(2) % channels || !std::isfinite(eps) || eps < 0 ||
        w_gate.has_value() != inject.has_value()) {
      throw std::invalid_argument("text_gated_residual: invalid channels, gate or eps");
    }
    const auto d = x.size(2);
    auto check = [&](const Tensor& t, DataType dtype) {
      if (t.device() != x.device() || t.dtype() != dtype || !t.IsContiguous())
        throw std::invalid_argument("text_gated_residual: invalid device, dtype or layout");
    };
    for (const auto& t : {x, w_down, w_up, mixed}) check(t, x.dtype());
    if (w_down.ndim() != 2 || !w_down.size(0) || w_down.size(1) != d ||
        w_up.ndim() != 2 || w_up.size(0) != d || w_up.size(1) != w_down.size(0))
      throw std::invalid_argument("text_gated_residual: invalid projections");
    auto matches = [&](const Tensor& t, size_t width) {
      return t.ndim() == 3 && t.size(0) == x.size(0) &&
             t.size(1) == x.size(1) && t.size(2) == width;
    };
    if (!matches(mixed, d / channels))
      throw std::invalid_argument("text_gated_residual: invalid mixed shape");
    if (gamma) {
      check(*gamma, DataType::kFloat32);
      if (gamma->ndim() != 1 || gamma->size(0) != d)
        throw std::invalid_argument("text_gated_residual: invalid gamma");
    }
    if (w_gate) {
      check(*w_gate, x.dtype());
      check(*inject, x.dtype());
      const auto count = static_cast<size_t>(channels);
      if (w_gate->ndim() != 2 || w_gate->size(0) != count ||
          w_gate->size(1) != d || !matches(*inject, count))
        throw std::invalid_argument("text_gated_residual: invalid gate shape");
    }
  }

  virtual void operator()(const Tensor x, const Tensor w_down, const Tensor w_up,
                          const std::optional<Tensor> w_gate, int64_t channels,
                          const std::optional<Tensor> gamma, float eps,
                          Tensor mixed, std::optional<Tensor> inject) const = 0;
};

}  // namespace infini::ops
#endif
