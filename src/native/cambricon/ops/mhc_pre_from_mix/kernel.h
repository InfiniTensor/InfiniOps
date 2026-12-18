#pragma once

#include <cmath>

#include "base/mhc_pre_from_mix.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMhcPreFromMixLaunch(cnrtQueue_t queue, int cores, int clusters,
                                  const Tensor& residual, const Tensor& mixes,
                                  const Tensor& hc_scale, const Tensor& hc_base,
                                  float hc_pre_eps, float hc_sinkhorn_eps,
                                  float hc_post_mult_value,
                                  int64_t sinkhorn_repeat, Tensor& post_mix,
                                  Tensor& comb_mix, Tensor& layer_input);

template <>
class Operator<MhcPreFromMix, Device::Type::kCambricon> : public MhcPreFromMix {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor residual, const Tensor mixes,
                       const Tensor hc_scale, const Tensor hc_base,
                       double hc_pre_eps, double hc_sinkhorn_eps,
                       double hc_post_mult_value, int64_t sinkhorn_repeat,
                       Tensor post_mix, Tensor comb_mix, Tensor layer_input) {
    if (residual.device().type() != Device::Type::kCambricon ||
        residual.device().index() < 0 || residual.ndim() < 3 ||
        residual.numel() == 0 || residual.size(-2) != 4 ||
        residual.size(-1) > 4096 || residual.size(-1) % 128 != 0 ||
        !std::isfinite(hc_pre_eps) || hc_pre_eps < 0.0 ||
        !std::isfinite(hc_sinkhorn_eps) || hc_sinkhorn_eps <= 0.0 ||
        !std::isfinite(hc_post_mult_value) || sinkhorn_repeat < 1 ||
        sinkhorn_repeat > 1024)
      return false;
    for (const auto& t :
         {residual, mixes, hc_base, hc_scale, post_mix, comb_mix, layer_input})
      if (t.device() != residual.device() || !t.IsContiguous() || !t.data())
        return false;
    Tensor::Shape outer(residual.shape());
    const auto hidden = outer.back();
    outer.resize(outer.size() - 2);
    auto mix_shape = outer;
    mix_shape.push_back(24);
    auto post_shape = outer;
    post_shape.push_back(4);
    post_shape.push_back(1);
    auto comb_shape = outer;
    comb_shape.push_back(4);
    comb_shape.push_back(4);
    outer.push_back(hidden);
    const auto dtype = residual.dtype();
    return dtype == DataType::kBFloat16 && mixes.dtype() == dtype &&
           layer_input.dtype() == dtype &&
           (post_mix.dtype() == dtype ||
            post_mix.dtype() == DataType::kFloat32) &&
           comb_mix.dtype() == post_mix.dtype() &&
           hc_base.dtype() == DataType::kFloat32 &&
           hc_scale.dtype() == DataType::kFloat32 &&
           mixes.shape() == mix_shape && hc_base.shape() == Tensor::Shape{24} &&
           hc_scale.shape() == Tensor::Shape{3} &&
           layer_input.shape() == outer && post_mix.shape() == post_shape &&
           comb_mix.shape() == comb_shape;
  }

  Operator(const Tensor residual, const Tensor mixes, const Tensor hc_scale,
           const Tensor hc_base, double hc_pre_eps, double hc_sinkhorn_eps,
           double hc_post_mult_value, int64_t sinkhorn_repeat, Tensor post_mix,
           Tensor comb_mix, Tensor layer_input)
      : MhcPreFromMix(residual, mixes, hc_scale, hc_base, hc_pre_eps,
                      hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                      post_mix, comb_mix, layer_input),
        device_(residual.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  void operator()(const Tensor residual, const Tensor mixes,
                  const Tensor hc_scale, const Tensor hc_base,
                  double hc_pre_eps, double hc_sinkhorn_eps,
                  double hc_post_mult_value, int64_t sinkhorn_repeat,
                  Tensor post_mix, Tensor comb_mix,
                  Tensor layer_input) const override {
    if (residual.device() != device_ ||
        !supports(residual, mixes, hc_scale, hc_base, hc_pre_eps,
                  hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                  post_mix, comb_mix, layer_input)) {
      throw std::invalid_argument(
          "Invalid Cambricon mhc_pre_from_mix arguments");
    }
    CambriconMhcPreFromMixLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, residual, mixes,
        hc_scale, hc_base, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
        sinkhorn_repeat, post_mix, comb_mix, layer_input);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
