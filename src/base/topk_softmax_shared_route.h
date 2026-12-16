#ifndef INFINI_OPS_BASE_TOPK_SOFTMAX_SHARED_ROUTE_H_
#define INFINI_OPS_BASE_TOPK_SOFTMAX_SHARED_ROUTE_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"
#include "topk_softmax.h"

namespace infini::ops {

// TopkSoftmax that also appends an always-selected shared expert as the last
// routing column:
//   weights[t, 0:k] = topk softmax weights, ids[t, 0:k] = selected experts
//   weights[t, k]   = sigmoid(shared_logits[t]), ids[t, k] = shared_expert
// Replaces the separate MoeAppendSharedRoute launch. The top-k part reuses the
// warp kernel. Floating-point reduction order may differ from the block path.
class TopkSoftmaxSharedRoute : public Operator<TopkSoftmaxSharedRoute> {
 public:
  TopkSoftmaxSharedRoute(const Tensor gating_output, std::optional<Tensor> bias,
                         std::optional<Tensor> is_padding,
                         const Tensor shared_logits, bool renormalize,
                         int64_t shared_expert, Tensor topk_weights,
                         Tensor topk_indices, Tensor token_expert_indices)
      : renormalize_{renormalize}, shared_expert_{shared_expert} {
    if (gating_output.ndim() != 2 || topk_weights.ndim() != 2 ||
        topk_weights.size(1) < 2 || shared_logits.ndim() != 2 ||
        shared_logits.size(0) != gating_output.size(0) ||
        shared_logits.size(1) != 1 || shared_logits.stride(1) != 1 ||
        shared_logits.stride(0) < 0 ||
        shared_logits.device() != gating_output.device() ||
        shared_logits.dtype() != gating_output.dtype()) {
      throw std::invalid_argument(
          "TopkSoftmaxSharedRoute requires matching shared logits [tokens, 1]");
    }
    tokens_ = gating_output.size(0);
    num_experts_ = gating_output.size(1);
    topk_ = topk_weights.size(1) - 1;
    shared_stride_ = static_cast<size_t>(shared_logits.stride(0));
    if (token_expert_indices.dtype() != DataType::kInt32) {
      throw std::invalid_argument(
          "TopkSoftmaxSharedRoute requires int32 token_expert_indices");
    }
    if (is_padding &&
        (is_padding->device() != gating_output.device() ||
         is_padding->dtype() != DataType::kBool || is_padding->ndim() != 1 ||
         is_padding->numel() != tokens_ || !is_padding->IsContiguous())) {
      throw std::invalid_argument(
          "TopkSoftmaxSharedRoute requires contiguous bool is_padding [tokens] "
          "on the input device");
    }
    if (!(topk_weights.ndim() == 2 &&
          topk_weights.dtype() == DataType::kFloat32))
      throw std::invalid_argument(
          "topk_softmax_shared_route: invalid topk_weights");
    if (!(topk_indices.ndim() == 2 && topk_indices.dtype() == DataType::kInt32))
      throw std::invalid_argument(
          "topk_softmax_shared_route: invalid topk_indices");
    if (!(token_expert_indices.ndim() == 2))
      throw std::invalid_argument(
          "topk_softmax_shared_route: invalid token_expert_indices");
    if (!(topk_weights.size(0) == tokens_ && topk_indices.size(0) == tokens_ &&
          token_expert_indices.size(0) == tokens_))
      throw std::invalid_argument(
          "topk_softmax_shared_route: invalid topk_weights");
    if (!(topk_indices.size(1) == topk_ + 1 &&
          token_expert_indices.size(1) == topk_ + 1))
      throw std::invalid_argument(
          "topk_softmax_shared_route: invalid topk_indices");
    if (bias.has_value())
      throw std::invalid_argument(
          "topk_softmax_shared_route: bias is unsupported");
    if (!(topk_ > 0 && topk_ <= 16 && topk_ <= num_experts_ &&
          num_experts_ <= 256))
      throw std::invalid_argument(
          "topk_softmax_shared_route: requires 1 <= topk <= min(experts,16) "
          "and experts <= 256");
    // A single row may be a slice of the merged router/shared projection.
    // Only multi-row inputs require a packed leading stride.
    if (gating_output.stride(1) != 1 ||
        (tokens_ > 1 &&
         gating_output.stride(0) != static_cast<ptrdiff_t>(num_experts_)))
      throw std::invalid_argument("Expected packed rows of router logits");
    for (const auto& tensor :
         {topk_weights, topk_indices, token_expert_indices}) {
      if (!(tensor.IsContiguous() && tensor.device() == gating_output.device()))
        throw std::invalid_argument(
            "topk_softmax_shared_route: invalid tensor");
    }
  }

  virtual void operator()(const Tensor gating_output,
                          std::optional<Tensor> bias,
                          std::optional<Tensor> is_padding,
                          const Tensor shared_logits, bool renormalize,
                          int64_t shared_expert, Tensor topk_weights,
                          Tensor topk_indices,
                          Tensor token_expert_indices) const = 0;

 protected:
  size_t tokens_{0};
  size_t num_experts_{0};
  size_t topk_{0};
  bool renormalize_{false};
  int64_t shared_expert_{-1};
  size_t shared_stride_{0};
};

}  // namespace infini::ops
#endif
