#pragma once

#include "base/moe_unpermute.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMoeUnpermuteLaunch(
    cnrtQueue_t queue, int cores, int clusters,
    const Tensor permuted_hidden_states,
    const std::optional<Tensor> topk_weights, const Tensor inv_permuted_idx,
    const std::optional<Tensor> expert_first_token_offset, Tensor out);

template <>
class Operator<MoeUnpermute, Device::Type::kCambricon> : public MoeUnpermute {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor permuted_hidden_states,
                       const std::optional<Tensor> topk_weights,
                       const Tensor inv_permuted_idx,
                       const std::optional<Tensor> expert_first_token_offset,
                       Tensor out) {
    const auto device = permuted_hidden_states.device();
    const auto valid = [device](const Tensor& t) {
      return t.device() == device && t.IsContiguous() && t.data();
    };
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        !valid(permuted_hidden_states) || permuted_hidden_states.ndim() != 2 ||
        permuted_hidden_states.dtype() != DataType::kBFloat16 || !valid(out) ||
        out.ndim() != 2 || out.numel() == 0 ||
        out.dtype() != permuted_hidden_states.dtype() || out.size(1) > 16384 ||
        out.size(1) != permuted_hidden_states.size(1) ||
        !valid(inv_permuted_idx) ||
        inv_permuted_idx.dtype() != DataType::kInt32 ||
        inv_permuted_idx.numel() != permuted_hidden_states.size(0) ||
        inv_permuted_idx.numel() % out.size(0) != 0) {
      return false;
    }
    const auto topk = inv_permuted_idx.numel() / out.size(0);
    const auto shape = Tensor::Shape{out.size(0), topk};
    return topk > 0 && topk <= 32 &&
           (inv_permuted_idx.ndim() == 1 ||
            inv_permuted_idx.shape() == shape) &&
           (!topk_weights || (valid(*topk_weights) &&
                              topk_weights->dtype() == DataType::kFloat32 &&
                              topk_weights->shape() == shape)) &&
           (!expert_first_token_offset ||
            (valid(*expert_first_token_offset) &&
             expert_first_token_offset->dtype() == DataType::kInt32 &&
             expert_first_token_offset->ndim() == 1 &&
             expert_first_token_offset->numel() > 0));
  }

  Operator(const Tensor permuted_hidden_states,
           const std::optional<Tensor> topk_weights,
           const Tensor inv_permuted_idx,
           const std::optional<Tensor> expert_first_token_offset, Tensor out)
      : MoeUnpermute(permuted_hidden_states, topk_weights, inv_permuted_idx,
                     expert_first_token_offset, out),
        device_(permuted_hidden_states.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  void operator()(const Tensor permuted_hidden_states,
                  const std::optional<Tensor> topk_weights,
                  const Tensor inv_permuted_idx,
                  const std::optional<Tensor> expert_first_token_offset,
                  Tensor out) const override {
    if (permuted_hidden_states.device() != device_ ||
        !supports(permuted_hidden_states, topk_weights, inv_permuted_idx,
                  expert_first_token_offset, out)) {
      throw std::invalid_argument("Invalid Cambricon moe_unpermute arguments");
    }
    CambriconMoeUnpermuteLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                clusters_, permuted_hidden_states, topk_weights,
                                inv_permuted_idx, expert_first_token_offset,
                                out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
