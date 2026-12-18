#ifndef INFINI_OPS_CAMBRICON_MHC_POST_KERNEL_H_
#define INFINI_OPS_CAMBRICON_MHC_POST_KERNEL_H_

#include <cmath>

#include "base/mhc_post.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMhcPostLaunch(cnrtQueue_t queue, int cores, int clusters,
                            const Tensor& x, const Tensor& residual,
                            const Tensor& post_layer_mix,
                            const Tensor& comb_res_mix, Tensor& out);

template <>
class Operator<MhcPost, Device::Type::kCambricon> : public MhcPost {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor residual,
                       const Tensor post_layer_mix, const Tensor comb_res_mix,
                       Tensor out) {
    if (x.device().type() != Device::Type::kCambricon || x.device().index() < 0)
      return false;
    for (const auto& t : {x, residual, post_layer_mix, comb_res_mix, out})
      if (t.device() != x.device() || !t.IsContiguous()) return false;

    if (x.ndim() < 2 || x.numel() == 0 || x.size(-1) > 4096 ||
        x.size(-1) % 128 != 0)
      return false;
    Tensor::Shape outer(x.shape());
    const auto hidden = outer.back();
    outer.resize(outer.size() - 1);
    auto residual_shape = outer;
    residual_shape.push_back(4);
    residual_shape.push_back(hidden);
    auto post_shape = outer;
    post_shape.push_back(4);
    post_shape.push_back(1);
    auto comb_shape = outer;
    comb_shape.push_back(4);
    comb_shape.push_back(4);
    return x.dtype() == DataType::kBFloat16 && residual.dtype() == x.dtype() &&
           out.dtype() == x.dtype() &&
           (post_layer_mix.dtype() == x.dtype() ||
            post_layer_mix.dtype() == DataType::kFloat32) &&
           comb_res_mix.dtype() == post_layer_mix.dtype() &&
           residual.shape() == residual_shape &&
           out.shape() == residual.shape() &&
           post_layer_mix.shape() == post_shape &&
           comb_res_mix.shape() == comb_shape;
  }

  Operator(const Tensor x, const Tensor residual, const Tensor post_layer_mix,
           const Tensor comb_res_mix, Tensor out)
      : MhcPost(x, residual, post_layer_mix, comb_res_mix, out),
        device_(x.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }
  void operator()(const Tensor x, const Tensor residual,
                  const Tensor post_layer_mix, const Tensor comb_res_mix,
                  Tensor out) const override {
    if (x.device() != device_ ||
        !supports(x, residual, post_layer_mix, comb_res_mix, out))
      throw std::invalid_argument("Invalid Cambricon MhcPost arguments");
    for (const auto& t : {x, residual, post_layer_mix, comb_res_mix, out})
      if (!t.data())
        throw std::invalid_argument("Missing Cambricon MhcPost storage");
    CambriconMhcPostLaunch(static_cast<cnrtQueue_t>(stream_), cores_, clusters_,
                           x, residual, post_layer_mix, comb_res_mix, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
