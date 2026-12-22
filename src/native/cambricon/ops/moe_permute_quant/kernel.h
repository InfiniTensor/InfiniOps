#pragma once

#include "base/moe_permute_quant.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMoePermuteQuantLaunch(cnrtQueue_t queue, int cores, int clusters,
                                    const Tensor input, const Tensor ids,
                                    const Tensor weights, int64_t first_expert,
                                    Tensor packed, Tensor scales,
                                    Tensor offsets, Tensor row_map,
                                    Tensor routed_weights);

template <>
class Operator<MoePermuteQuant, Device::Type::kCambricon>
    : public MoePermuteQuant {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor ids,
                       const Tensor weights, int64_t first_expert,
                       Tensor packed, Tensor scales, Tensor offsets,
                       Tensor row_map, Tensor routed_weights) {
    const auto device = input.device();
    const auto valid = [device](const Tensor& t, DataType type) {
      return t.device() == device && t.IsContiguous() && t.data() &&
             t.dtype() == type;
    };
    return device.type() == Device::Type::kCambricon && device.index() >= 0 &&
           valid(input, DataType::kBFloat16) && input.ndim() == 2 &&
           input.numel() && input.size(1) == 4096 &&
           valid(ids, DataType::kInt32) && ids.ndim() == 2 &&
           ids.size(0) == input.size(0) && ids.size(1) && ids.size(1) <= 32 &&
           ids.numel() <= 2048 && first_expert >= 0 && first_expert <= 224 &&
           valid(weights, DataType::kFloat32) &&
           weights.shape() == ids.shape() && valid(packed, DataType::kInt8) &&
           packed.shape() == Tensor::Shape{ids.numel(), input.size(1)} &&
           valid(scales, DataType::kFloat32) &&
           scales.shape() == Tensor::Shape{ids.numel()} &&
           valid(offsets, DataType::kInt32) &&
           offsets.shape() == Tensor::Shape{33} &&
           valid(row_map, DataType::kInt32) && row_map.shape() == ids.shape() &&
           valid(routed_weights, DataType::kBFloat16) &&
           routed_weights.shape() == scales.shape();
  }

  Operator(const Tensor input, const Tensor ids, const Tensor weights,
           int64_t first_expert, Tensor packed, Tensor scales, Tensor offsets,
           Tensor row_map, Tensor routed_weights)
      : MoePermuteQuant(input, ids, weights, first_expert, packed, scales,
                        offsets, row_map, routed_weights),
        device_(input.device()) {
    if (!supports(input, ids, weights, first_expert, packed, scales, offsets,
                  row_map, routed_weights)) {
      throw std::invalid_argument("Invalid moe_permute_quant arguments");
    }
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  void operator()(const Tensor input, const Tensor ids, const Tensor weights,
                  int64_t first_expert, Tensor packed, Tensor scales,
                  Tensor offsets, Tensor row_map,
                  Tensor routed_weights) const override {
    if (input.device() != device_ ||
        !supports(input, ids, weights, first_expert, packed, scales, offsets,
                  row_map, routed_weights)) {
      throw std::invalid_argument("Invalid moe_permute_quant invocation");
    }
    CambriconMoePermuteQuantLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                   clusters_, input, ids, weights, first_expert,
                                   packed, scales, offsets, row_map,
                                   routed_weights);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
