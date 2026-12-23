#pragma once

#include <cmath>
#include <limits>

#include "base/topk_softplus_sqrt.h"
#include "native/cambricon/common.h"

namespace infini::ops {

struct TopkSoftplusSqrtOptions {
  bool renormalize;
  float routed_scaling_factor;
  const bool* is_padding;
  int32_t* token_expert_indices;
};

void CambriconTopkSoftplusSqrtLaunch(
    cnrtQueue_t queue, int cores, int clusters, const Tensor& gating_output,
    const std::optional<Tensor>& correction_bias,
    const std::optional<Tensor>& input_ids,
    const std::optional<Tensor>& tid2eid,
    const std::optional<Tensor>& router_weight, Tensor& topk_weights,
    Tensor& topk_ids, TopkSoftplusSqrtOptions options);

template <>
class Operator<TopkSoftplusSqrt, Device::Type::kCambricon>
    : public TopkSoftplusSqrt {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor gating_output, bool renormalize,
                       double routed_scaling_factor,
                       const std::optional<Tensor> correction_bias,
                       const std::optional<Tensor> input_ids,
                       const std::optional<Tensor> tid2eid,
                       const std::optional<Tensor> is_padding,
                       const std::optional<Tensor> router_weight,
                       const Tensor topk_weights, const Tensor topk_ids,
                       const std::optional<Tensor> token_expert_indices) {
    const auto dtype = gating_output.dtype();
    const auto device = gating_output.device();
    const auto valid_tensor = [device](const Tensor& value) {
      return value.device() == device && value.IsContiguous() && value.data();
    };
    const auto integer = [](DataType type) {
      return type == DataType::kInt32 || type == DataType::kInt64;
    };
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        gating_output.ndim() != 2 || !gating_output.numel() ||
        !valid_tensor(gating_output) ||
        (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
         dtype != DataType::kBFloat16) ||
        !std::isfinite(static_cast<float>(routed_scaling_factor)) ||
        !valid_tensor(topk_weights) || topk_weights.ndim() != 2 ||
        topk_weights.size(0) != gating_output.size(0) ||
        topk_weights.dtype() != DataType::kFloat32 || !valid_tensor(topk_ids) ||
        topk_ids.dtype() != DataType::kInt32 ||
        topk_ids.shape() != topk_weights.shape() ||
        input_ids.has_value() != tid2eid.has_value() ||
        (router_weight &&
         (!tid2eid || !valid_tensor(*router_weight) ||
          router_weight->ndim() != 2 ||
          router_weight->size(1) != gating_output.size(1) ||
          router_weight->dtype() != dtype || gating_output.size(1) % 32 != 0 ||
          gating_output.size(1) > 8192))) {
      return false;
    }
    const auto tokens = gating_output.size(0);
    const auto experts =
        router_weight ? router_weight->size(0) : gating_output.size(1);
    const auto topk = topk_weights.size(1);
    return experts <= 256 && topk > 0 && topk <= 32 && topk <= experts &&
           (!correction_bias ||
            (!tid2eid && valid_tensor(*correction_bias) &&
             correction_bias->dtype() == DataType::kFloat32 &&
             correction_bias->ndim() == 1 &&
             correction_bias->size(0) == experts)) &&
           (!tid2eid ||
            (valid_tensor(*input_ids) && integer(input_ids->dtype()) &&
             input_ids->numel() == tokens && valid_tensor(*tid2eid) &&
             integer(tid2eid->dtype()) && tid2eid->ndim() == 2 &&
             tid2eid->size(0) > 0 && tid2eid->size(1) == topk)) &&
           (!is_padding ||
            (valid_tensor(*is_padding) &&
             is_padding->dtype() == DataType::kBool &&
             is_padding->ndim() == 1 && is_padding->numel() == tokens)) &&
           (!token_expert_indices ||
            (valid_tensor(*token_expert_indices) &&
             token_expert_indices->dtype() == DataType::kInt32 &&
             token_expert_indices->shape() == topk_weights.shape() &&
             topk_weights.numel() <= std::numeric_limits<int32_t>::max()));
  }

  Operator(const Tensor gating_output, bool renormalize,
           double routed_scaling_factor,
           const std::optional<Tensor> correction_bias,
           const std::optional<Tensor> input_ids,
           const std::optional<Tensor> tid2eid,
           const std::optional<Tensor> is_padding,
           const std::optional<Tensor> router_weight, Tensor topk_weights,
           Tensor topk_ids, std::optional<Tensor> token_expert_indices)
      : TopkSoftplusSqrt(gating_output, renormalize, routed_scaling_factor,
                         correction_bias, input_ids, tid2eid, is_padding,
                         router_weight, topk_weights, topk_ids,
                         token_expert_indices),
        device_(gating_output.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  void operator()(const Tensor gating_output, bool renormalize,
                  double routed_scaling_factor,
                  const std::optional<Tensor> correction_bias,
                  const std::optional<Tensor> input_ids,
                  const std::optional<Tensor> tid2eid,
                  const std::optional<Tensor> is_padding,
                  const std::optional<Tensor> router_weight,
                  Tensor topk_weights, Tensor topk_ids,
                  std::optional<Tensor> token_expert_indices) const override {
    if (gating_output.device() != device_ ||
        !supports(gating_output, renormalize, routed_scaling_factor,
                  correction_bias, input_ids, tid2eid, is_padding,
                  router_weight, topk_weights, topk_ids,
                  token_expert_indices)) {
      throw std::invalid_argument(
          "Invalid Cambricon topk_softplus_sqrt arguments");
    }
    const TopkSoftplusSqrtOptions options{
        renormalize,
        static_cast<float>(routed_scaling_factor),
        is_padding ? static_cast<const bool*>(is_padding->data()) : nullptr,
        token_expert_indices
            ? static_cast<int32_t*>(token_expert_indices->data())
            : nullptr,
    };
    CambriconTopkSoftplusSqrtLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                    clusters_, gating_output, correction_bias,
                                    input_ids, tid2eid, router_weight,
                                    topk_weights, topk_ids, options);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
