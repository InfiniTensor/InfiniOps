#pragma once

#include "base/rms_rope_cache.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconRmsRopeCacheLaunch(cnrtQueue_t queue, int cores, int clusters,
                                 const Tensor input, const Tensor weight,
                                 const Tensor positions, const Tensor table,
                                 const Tensor slots, float eps, Tensor cache);

template <>
class Operator<RmsRopeCache, Device::Type::kCambricon> : public RmsRopeCache {
 public:
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor positions, const Tensor table,
                       const Tensor slots, float eps, Tensor cache) {
    if (input.device().type() != Device::Type::kCambricon ||
        input.device().index() < 0 || !(eps > 0))
      return false;
    for (const auto& t : {weight, positions, table, slots, cache})
      if (t.device() != input.device() || !t.IsContiguous() || !t.data())
        return false;
    return input.data() && input.ndim() == 2 && input.size(1) == 512 &&
           input.size(0) > 0 && input.strides()[1] == 1 &&
           input.strides()[0] >= 512 && input.dtype() == DataType::kBFloat16 &&
           weight.dtype() == input.dtype() && weight.ndim() == 1 &&
           weight.numel() == 512 && positions.ndim() == 1 &&
           positions.size(0) == input.size(0) &&
           positions.dtype() == DataType::kInt64 && table.ndim() == 2 &&
           table.dtype() == input.dtype() && table.size(0) > 0 &&
           table.size(1) == 64 && slots.ndim() == 1 &&
           slots.size(0) == input.size(0) &&
           (slots.dtype() == DataType::kInt64 ||
            slots.dtype() == DataType::kInt32) &&
           cache.ndim() == 3 && cache.numel() > 0 && cache.size(2) == 512 &&
           cache.dtype() == input.dtype();
  }
  Operator(const Tensor input, const Tensor weight, const Tensor positions,
           const Tensor table, const Tensor slots, float eps, Tensor cache)
      : RmsRopeCache(input, weight, positions, table, slots, eps, cache),
        device_(input.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }
  void operator()(const Tensor input, const Tensor weight,
                  const Tensor positions, const Tensor table,
                  const Tensor slots, float eps, Tensor cache) const override {
    if (input.device() != device_ ||
        !supports(input, weight, positions, table, slots, eps, cache))
      throw std::invalid_argument("Invalid rms_rope_cache arguments");
    CambriconRmsRopeCacheLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                clusters_, input, weight, positions, table,
                                slots, eps, cache);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
