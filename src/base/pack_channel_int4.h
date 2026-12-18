#pragma once
#include <climits>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {
// Custom load-time conversion from compressed-tensors symmetric INT4 to
// the device provider's grouped GEMM layout. Pass local expert shards only.
class PackChannelInt4 : public Operator<PackChannelInt4> {
 public:
  PackChannelInt4(const Tensor weight, const Tensor scale, Tensor packed,
                  Tensor channel_scale) {
    if (weight.ndim() != 3 || weight.dtype() != DataType::kInt32 ||
        !weight.size(1) || !weight.size(2) || weight.size(2) > INT_MAX / 4 ||
        scale.ndim() != 3 || scale.size(0) != weight.size(0) ||
        scale.size(1) != weight.size(1) || scale.size(2) != 1 ||
        scale.dtype() != DataType::kBFloat16 ||
        channel_scale.dtype() != DataType::kFloat32 ||
        channel_scale.shape() != scale.shape() || packed.ndim() != 3 ||
        packed.size(0) != weight.size(0) || packed.size(1) != weight.size(1) ||
        packed.size(2) != weight.size(2) * 4 ||
        packed.dtype() != DataType::kInt8)
      throw std::invalid_argument(
          "PackChannelInt4 expects INT32 [E,N,K/8], BF16 [E,N,1], INT8 "
          "[E,N,K/2], FP32 [E,N,1]");
    for (const auto& t : {weight, scale, packed, channel_scale})
      if (!t.IsContiguous() || t.device() != weight.device())
        throw std::invalid_argument("invalid PackChannelInt4 storage");
  }
  virtual void operator()(const Tensor weight, const Tensor scale,
                          Tensor packed, Tensor channel_scale) const = 0;
};
}  // namespace infini::ops
