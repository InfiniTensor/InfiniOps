#ifndef INFINI_OPS_BASE_W4A8_GROUP_GEMM_H_
#define INFINI_OPS_BASE_W4A8_GROUP_GEMM_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Grouped GEMM over int4-packed expert weights (two 4-bit values per int8 byte)
// and int8 activations, following the `w4a8_group_gemm` operator exposed by
// SGLang's sgl-kernel. Experts occupy contiguous row ranges of `input` sized by
// `tokens_per_experts`. `sorted_token_ids` optionally supplies the expert-sorted
// flat positions for the down-projection GEMM. `trans_weight` selects the
// `[num_experts, out, in/2]` (true) or `[num_experts, in/2, out]` (false) weight
// layout; `is_decode` selects the packed decode token layout.
class W4a8GroupGemm : public Operator<W4a8GroupGemm> {
 public:
  W4a8GroupGemm(const Tensor input, const Tensor weight, const Tensor input_scale,
                const Tensor weight_scale, const Tensor tokens_per_experts,
                std::optional<Tensor> sorted_token_ids,
                std::optional<Tensor> bias, const bool trans_weight,
                const bool is_decode, Tensor out)
      : input_metadata_{input},
        weight_metadata_{weight},
        input_scale_metadata_{input_scale},
        weight_scale_metadata_{weight_scale},
        tokens_per_experts_metadata_{tokens_per_experts},
        sorted_token_ids_metadata_{sorted_token_ids},
        bias_metadata_{bias},
        out_metadata_{out},
        trans_weight_{trans_weight},
        is_decode_{is_decode},
        device_index_{out.device().index()} {
    Validate(input, weight, input_scale, weight_scale, tokens_per_experts,
             sorted_token_ids, bias, out);
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor input_scale, const Tensor weight_scale,
                          const Tensor tokens_per_experts,
                          std::optional<Tensor> sorted_token_ids,
                          std::optional<Tensor> bias, const bool trans_weight,
                          const bool is_decode, Tensor out) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor input, const Tensor weight,
                            const Tensor input_scale,
                            const Tensor weight_scale,
                            const Tensor tokens_per_experts,
                            const std::optional<Tensor> sorted_token_ids,
                            const std::optional<Tensor> bias,
                            const Tensor out) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = [&](const auto& lhs, const auto& rhs) {
      return lhs.has_value() == rhs.has_value() &&
             (!lhs || same_metadata(*lhs, *rhs));
    };
    const auto matches =
        same_metadata(input_metadata_, input) &&
        same_metadata(weight_metadata_, weight) &&
        same_metadata(input_scale_metadata_, input_scale) &&
        same_metadata(weight_scale_metadata_, weight_scale) &&
        same_metadata(tokens_per_experts_metadata_, tokens_per_experts) &&
        same_optional(sorted_token_ids_metadata_, sorted_token_ids) &&
        same_optional(bias_metadata_, bias) &&
        same_metadata(out_metadata_, out);
    assert(matches && "`W4a8GroupGemm` call metadata must match descriptor");
  }

  bool trans_weight_{true};

  bool is_decode_{false};

  int device_index_{0};

  Tensor input_metadata_;

  Tensor weight_metadata_;

  Tensor input_scale_metadata_;

  Tensor weight_scale_metadata_;

  Tensor tokens_per_experts_metadata_;

  std::optional<Tensor> sorted_token_ids_metadata_;

  std::optional<Tensor> bias_metadata_;

  Tensor out_metadata_;

 private:
  static bool SameDevice(const Tensor& a, const Tensor& b) {
    return a.device() == b.device();
  }

  void Validate(const Tensor input, const Tensor weight,
                const Tensor input_scale, const Tensor weight_scale,
                const Tensor tokens_per_experts,
                const std::optional<Tensor>& sorted_token_ids,
                const std::optional<Tensor>& bias, const Tensor out) const {
    assert(input.ndim() == 2 && input.dtype() == DataType::kInt8 &&
           input.IsContiguous() &&
           "`W4a8GroupGemm` requires a contiguous int8 2D `input`");
    assert(weight.ndim() == 3 && weight.dtype() == DataType::kInt8 &&
           weight.IsContiguous() &&
           "`W4a8GroupGemm` requires a contiguous int8 3D packed `weight`");
    // `tokens_per_experts` may live on the host: the provider reads expert
    // counts on CPU for the prefill (non-packed) layout and on the device for
    // the packed decode layout.
    assert(tokens_per_experts.ndim() == 1 &&
               tokens_per_experts.dtype() == DataType::kInt32 &&
               tokens_per_experts.numel() == weight.size(0) &&
               "`W4a8GroupGemm` requires int32 `tokens_per_experts` of shape "
               "`[num_experts]`");
    assert(input_scale.dtype() == DataType::kFloat32 &&
           weight_scale.dtype() == DataType::kFloat32 &&
           "`W4a8GroupGemm` requires fp32 scales");
    assert(out.ndim() == 2 && out.size(0) == input.size(0) &&
           out.dtype() != DataType::kInt8 &&
           "`W4a8GroupGemm` requires a floating-point 2D `out` aligned with "
           "`input` rows");
    if (sorted_token_ids) {
      assert(sorted_token_ids->dtype() == DataType::kInt32 &&
             "`W4a8GroupGemm` requires int32 `sorted_token_ids`");
    }
    if (bias) {
      assert(bias->ndim() == 2 && bias->size(0) == weight.size(0) &&
             bias->size(1) == out.size(1) && bias->dtype() == out.dtype() &&
             "`W4a8GroupGemm` requires per-expert `bias` of shape "
             "`[num_experts, out]` matching the output dtype");
    }
    assert(SameDevice(out, input) && SameDevice(out, weight) &&
           SameDevice(out, input_scale) && SameDevice(out, weight_scale) &&
           (!bias || SameDevice(out, *bias)) &&
           "`W4a8GroupGemm` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_W4A8_GROUP_GEMM_H_
