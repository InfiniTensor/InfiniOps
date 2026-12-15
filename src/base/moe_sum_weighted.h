#ifndef INFINI_OPS_BASE_MOE_SUM_WEIGHTED_H_
#define INFINI_OPS_BASE_MOE_SUM_WEIGHTED_H_

#include <functional>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Custom weighted MoE reduction. For each token `t`:
//   out[t] = routed_scale * sum_k input[t, k, :] * topk_weights[t, k]
//          + residual_scale * residual[t].
// With no `topk_weights` and no `residual` this is vLLM's `moe_sum`.
class MoeSumWeighted : public Operator<MoeSumWeighted> {
 public:
  MoeSumWeighted(const Tensor input, std::optional<Tensor> topk_weights,
                 std::optional<Tensor> residual, const double routed_scale,
                 const double residual_scale, Tensor out)
      : input_metadata_{input},
        topk_weights_metadata_{topk_weights},
        residual_metadata_{residual},
        out_metadata_{out},
        routed_scale_{routed_scale},
        residual_scale_{residual_scale},
        device_index_{out.device().index()} {
    Validate(input, topk_weights, residual, out);
  }

  virtual void operator()(const Tensor input,
                          std::optional<Tensor> topk_weights,
                          std::optional<Tensor> residual,
                          const double routed_scale,
                          const double residual_scale, Tensor out) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor input,
                            const std::optional<Tensor> topk_weights,
                            const std::optional<Tensor> residual,
                            const double routed_scale,
                            const double residual_scale,
                            const Tensor out) const {
    assert(routed_scale == routed_scale_ && residual_scale == residual_scale_ &&
           "`MoeSumWeighted` attributes changed after descriptor creation");
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = [&](const auto& lhs, const auto& rhs) {
      return lhs.has_value() == rhs.has_value() &&
             (!lhs || same_metadata(*lhs, *rhs));
    };
    const auto matches = same_metadata(input_metadata_, input) &&
                         same_optional(topk_weights_metadata_, topk_weights) &&
                         same_optional(residual_metadata_, residual) &&
                         same_metadata(out_metadata_, out);
    assert(matches && "`MoeSumWeighted` call metadata must match descriptor");
  }

  double routed_scale_{1.0};

  double residual_scale_{1.0};

  int device_index_{0};

  Tensor input_metadata_;

  std::optional<Tensor> topk_weights_metadata_;

  std::optional<Tensor> residual_metadata_;

  Tensor out_metadata_;

 private:
  void Validate(const Tensor input, const std::optional<Tensor>& topk_weights,
                const std::optional<Tensor>& residual, const Tensor out) const {
    assert(input.ndim() == 3 && input.IsContiguous() &&
           "`MoeSumWeighted` requires a contiguous 3D `input` of shape "
           "`[tokens, topk, hidden]`");
    assert(out.ndim() == 2 && out.IsContiguous() &&
           out.size(0) == input.size(0) && out.size(1) == input.size(2) &&
           out.dtype() == input.dtype() &&
           "`MoeSumWeighted` requires `out` of shape `[tokens, hidden]` with "
           "the input dtype");
    if (topk_weights) {
      assert(topk_weights->numel() == input.size(0) * input.size(1) &&
             topk_weights->dtype() == DataType::kFloat32 &&
             "`MoeSumWeighted` requires fp32 `topk_weights` of shape "
             "`[tokens, topk]`");
    }
    if (residual) {
      assert(residual->numel() == out.numel() &&
             residual->dtype() == out.dtype() &&
             "`MoeSumWeighted` requires `residual` matching `out`");
    }
    assert(out.device() == input.device() &&
           (!topk_weights || topk_weights->device() == input.device()) &&
           (!residual || residual->device() == input.device()) &&
           "`MoeSumWeighted` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MOE_SUM_WEIGHTED_H_
