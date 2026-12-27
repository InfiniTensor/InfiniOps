#pragma once

#include "operator.h"

namespace infini::ops {

// mHC pre with the RMS-normalized projection supplied as mixes. Outputs follow
// mHC pre order: post_mix [..., hc, 1], comb_mix [..., hc, hc], layer_input
// [..., hidden].
class MhcPreFromMix : public Operator<MhcPreFromMix> {
 public:
  MhcPreFromMix(const Tensor residual, const Tensor mixes,
                const Tensor hc_scale, const Tensor hc_base, double hc_pre_eps,
                double hc_sinkhorn_eps, double hc_post_mult_value,
                int64_t sinkhorn_repeat, Tensor post_mix, Tensor comb_mix,
                Tensor layer_input) {}
  virtual void operator()(const Tensor residual, const Tensor mixes,
                          const Tensor hc_scale, const Tensor hc_base,
                          double hc_pre_eps, double hc_sinkhorn_eps,
                          double hc_post_mult_value, int64_t sinkhorn_repeat,
                          Tensor post_mix, Tensor comb_mix,
                          Tensor layer_input) const = 0;
};

}  // namespace infini::ops
