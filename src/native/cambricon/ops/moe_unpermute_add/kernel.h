#pragma once

#include "base/moe_unpermute_add.h"
#include "native/cambricon/ops/moe_unpermute/kernel.h"

namespace infini::ops {

void CambriconMoeUnpermuteAddLaunch(cnrtQueue_t queue, int cores, int clusters,
                                    const Tensor routed, const Tensor row_map,
                                    const Tensor shared, Tensor out);

template <>
class Operator<MoeUnpermuteAdd, Device::Type::kCambricon>
    : public MoeUnpermuteAdd {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor routed, const Tensor row_map,
                       const Tensor shared, Tensor out) {
    using Permute = Operator<MoeUnpermute, Device::Type::kCambricon>;
    return Permute::supports(routed, std::nullopt, row_map, std::nullopt,
                             out) &&
           out.size(1) <= 4096 && out.size(1) % 128 == 0 && shared.data() &&
           shared.IsContiguous() && shared.device() == out.device() &&
           shared.dtype() == out.dtype() && shared.shape() == out.shape();
  }

  Operator(const Tensor routed, const Tensor row_map, const Tensor shared,
           Tensor out)
      : MoeUnpermuteAdd(routed, row_map, shared, out),
        device_(routed.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  void operator()(const Tensor routed, const Tensor row_map,
                  const Tensor shared, Tensor out) const override {
    if (routed.device() != device_ || !supports(routed, row_map, shared, out))
      throw std::invalid_argument("Invalid moe_unpermute_add arguments");
    CambriconMoeUnpermuteAddLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                   clusters_, routed, row_map, shared, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
