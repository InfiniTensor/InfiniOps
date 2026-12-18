#pragma once

#include "operator.h"

namespace infini::ops {

// Apply mHC post, then mHC pre and weighted RMS normalization.
// This follows the torch_mlu_ops fused_mhc tensor layouts.
class FusedMhc : public Operator<FusedMhc> {
 public:
  FusedMhc(const Tensor x, const Tensor residual_in, const Tensor post_in,
           const Tensor comb_in, const Tensor hc_fn, const Tensor hc_scale,
           const Tensor hc_base, const Tensor gamma, int64_t sinkhorn_iter,
           double eps, Tensor norm_out, Tensor residual_out, Tensor post_out,
           Tensor comb_out) {}
  virtual void operator()(const Tensor x, const Tensor residual_in,
                          const Tensor post_in, const Tensor comb_in,
                          const Tensor hc_fn, const Tensor hc_scale,
                          const Tensor hc_base, const Tensor gamma,
                          int64_t sinkhorn_iter, double eps, Tensor norm_out,
                          Tensor residual_out, Tensor post_out,
                          Tensor comb_out) const = 0;
};

}  // namespace infini::ops
