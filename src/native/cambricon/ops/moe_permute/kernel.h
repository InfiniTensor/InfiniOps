#pragma once

#include <climits>

#include "base/moe_permute.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMoePermuteLaunch(
    cnrtQueue_t queue, int cores, int clusters, const Tensor hidden_states,
    const Tensor topk_ids, const std::optional<Tensor> expert_map,
    int64_t first_expert, const std::optional<Tensor> topk_weights,
    Tensor permuted_hidden_states, Tensor expert_first_token_offset,
    Tensor inv_permuted_idx, std::optional<Tensor> permuted_idx,
    std::optional<Tensor> permuted_weights, void* scratch);

template <>
class Operator<MoePermute, Device::Type::kCambricon> : public MoePermute {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor hidden_states, const Tensor topk_ids,
                       const std::optional<Tensor> expert_map,
                       int64_t first_expert,
                       const std::optional<Tensor> topk_weights,
                       Tensor permuted_hidden_states,
                       Tensor expert_first_token_offset,
                       Tensor inv_permuted_idx,
                       std::optional<Tensor> permuted_idx,
                       std::optional<Tensor> permuted_weights) {
    const auto device = hidden_states.device();
    const auto valid = [device](const Tensor& t) {
      return t.device() == device && t.IsContiguous() && t.data();
    };
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        !valid(hidden_states) || hidden_states.ndim() != 2 ||
        !hidden_states.numel() ||
        hidden_states.dtype() != DataType::kBFloat16 ||
        hidden_states.size(1) > 16384 || !valid(topk_ids) ||
        topk_ids.ndim() != 2 || topk_ids.size(0) != hidden_states.size(0) ||
        topk_ids.size(1) == 0 || topk_ids.size(1) > 32 ||
        topk_ids.numel() > INT_MAX || topk_ids.dtype() != DataType::kInt32 ||
        !valid(expert_first_token_offset) ||
        expert_first_token_offset.ndim() != 1 ||
        expert_first_token_offset.dtype() != DataType::kInt32 ||
        expert_first_token_offset.numel() < 2 ||
        expert_first_token_offset.numel() > 257 || !valid(inv_permuted_idx) ||
        inv_permuted_idx.shape() != topk_ids.shape() ||
        inv_permuted_idx.dtype() != DataType::kInt32 ||
        !valid(permuted_hidden_states) ||
        permuted_hidden_states.dtype() != hidden_states.dtype() ||
        permuted_hidden_states.shape() !=
            Tensor::Shape{topk_ids.numel(), hidden_states.size(1)} ||
        topk_weights.has_value() != permuted_weights.has_value()) {
      return false;
    }
    return first_expert >= 0 && first_expert <= INT_MAX - 256 &&
           (!expert_map ||
            (first_expert == 0 && valid(*expert_map) &&
             expert_map->ndim() == 1 && expert_map->numel() > 0 &&
             expert_map->dtype() == DataType::kInt32)) &&
           (!permuted_idx ||
            (valid(*permuted_idx) && permuted_idx->ndim() == 1 &&
             permuted_idx->numel() == topk_ids.numel() &&
             permuted_idx->dtype() == DataType::kInt32)) &&
           (!topk_weights ||
            (valid(*topk_weights) && valid(*permuted_weights) &&
             topk_weights->shape() == topk_ids.shape() &&
             topk_weights->dtype() == DataType::kFloat32 &&
             permuted_weights->numel() == topk_ids.numel() &&
             permuted_weights->dtype() == hidden_states.dtype()));
  }

  Operator(const Tensor hidden_states, const Tensor topk_ids,
           const std::optional<Tensor> expert_map, int64_t first_expert,
           const std::optional<Tensor> topk_weights,
           Tensor permuted_hidden_states, Tensor expert_first_token_offset,
           Tensor inv_permuted_idx, std::optional<Tensor> permuted_idx,
           std::optional<Tensor> permuted_weights)
      : MoePermute(hidden_states, topk_ids, expert_map, first_expert,
                   topk_weights, permuted_hidden_states,
                   expert_first_token_offset, inv_permuted_idx, permuted_idx,
                   permuted_weights),
        device_(hidden_states.device()) {
    if (!supports(hidden_states, topk_ids, expert_map, first_expert,
                  topk_weights, permuted_hidden_states,
                  expert_first_token_offset, inv_permuted_idx, permuted_idx,
                  permuted_weights)) {
      throw std::invalid_argument("Invalid Cambricon moe_permute arguments");
    }
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
    bytes_ = ScratchBytes(expert_first_token_offset);
    default_workspace_ = cnrt_utils::AllocateDeviceBuffer(bytes_);
  }

  size_t workspace_size_in_bytes() const override { return bytes_; }

  void operator()(const Tensor hidden_states, const Tensor topk_ids,
                  const std::optional<Tensor> expert_map, int64_t first_expert,
                  const std::optional<Tensor> topk_weights,
                  Tensor permuted_hidden_states,
                  Tensor expert_first_token_offset, Tensor inv_permuted_idx,
                  std::optional<Tensor> permuted_idx,
                  std::optional<Tensor> permuted_weights) const override {
    if (hidden_states.device() != device_ ||
        !supports(hidden_states, topk_ids, expert_map, first_expert,
                  topk_weights, permuted_hidden_states,
                  expert_first_token_offset, inv_permuted_idx, permuted_idx,
                  permuted_weights) ||
        ScratchBytes(expert_first_token_offset) != bytes_ ||
        (workspace_ && workspace_size_in_bytes_ < bytes_)) {
      throw std::invalid_argument("Invalid Cambricon moe_permute invocation");
    }
    CambriconMoePermuteLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, hidden_states,
        topk_ids, expert_map, first_expert, topk_weights,
        permuted_hidden_states, expert_first_token_offset, inv_permuted_idx,
        permuted_idx, permuted_weights,
        workspace_ ? workspace_ : default_workspace_.get());
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  size_t ScratchBytes(const Tensor& expert_first_token_offset) const {
    return static_cast<size_t>(cores_) * clusters_ *
           (expert_first_token_offset.numel() - 1) * sizeof(int32_t);
  }

  Device device_;
  int cores_{};
  int clusters_{};
  size_t bytes_{};
  cnrt_utils::DeviceBuffer default_workspace_;
};

}  // namespace infini::ops
