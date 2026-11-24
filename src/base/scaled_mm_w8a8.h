#ifndef INFINI_OPS_BASE_SCALED_MM_W8A8_H_
#define INFINI_OPS_BASE_SCALED_MM_W8A8_H_

#include <functional>
#include <optional>

#include "operator.h"

namespace infini::ops {

// int8 x int8 GEMM with per-token fp32 activation scales, per-out-channel fp32
// weight scales and an optional bias. This mirrors vLLM's `cutlass_scaled_mm`
// contract while preserving the `trans_weight` weight-layout flag of the GLM
// W8A8 checkpoint: `b` is `[out, in]` when `trans_weight` is true and `[in, out]`
// otherwise.
class ScaledMmW8a8 : public Operator<ScaledMmW8a8> {
 public:
  ScaledMmW8a8(const Tensor a, const Tensor b, const Tensor a_scales,
               const Tensor b_scales, std::optional<Tensor> bias,
               const bool trans_weight, Tensor out)
      : a_metadata_{a},
        b_metadata_{b},
        a_scales_metadata_{a_scales},
        b_scales_metadata_{b_scales},
        bias_metadata_{bias},
        out_metadata_{out},
        trans_weight_{trans_weight},
        device_index_{out.device().index()} {
    Validate(a, b, a_scales, b_scales, bias, out);
  }

  virtual void operator()(const Tensor a, const Tensor b,
                          const Tensor a_scales, const Tensor b_scales,
                          std::optional<Tensor> bias, const bool trans_weight,
                          Tensor out) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor a, const Tensor b,
                            const Tensor a_scales, const Tensor b_scales,
                            const std::optional<Tensor> bias,
                            const Tensor out) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = bias_metadata_.has_value() == bias.has_value() &&
                               (!bias_metadata_ ||
                                same_metadata(*bias_metadata_, *bias));
    const auto matches =
        same_metadata(a_metadata_, a) && same_metadata(b_metadata_, b) &&
        same_metadata(a_scales_metadata_, a_scales) &&
        same_metadata(b_scales_metadata_, b_scales) && same_optional &&
        same_metadata(out_metadata_, out);
    assert(matches && "`ScaledMmW8a8` call metadata must match descriptor");
  }

  bool trans_weight_{true};

  int device_index_{0};

  Tensor a_metadata_;

  Tensor b_metadata_;

  Tensor a_scales_metadata_;

  Tensor b_scales_metadata_;

  std::optional<Tensor> bias_metadata_;

  Tensor out_metadata_;

 private:
  void Validate(const Tensor a, const Tensor b, const Tensor a_scales,
                const Tensor b_scales, const std::optional<Tensor>& bias,
                const Tensor out) const {
    assert(a.ndim() == 2 && a.dtype() == DataType::kInt8 && a.IsContiguous() &&
           "`ScaledMmW8a8` requires a contiguous int8 2D `a`");
    assert(b.ndim() == 2 && b.dtype() == DataType::kInt8 && b.IsContiguous() &&
           "`ScaledMmW8a8` requires a contiguous int8 2D `b`");
    assert(out.ndim() == 2 && out.size(0) == a.size(0) && out.IsContiguous() &&
           out.dtype() != DataType::kInt8 &&
           "`ScaledMmW8a8` requires a floating-point contiguous 2D `out`");
    assert(a_scales.dtype() == DataType::kFloat32 &&
           b_scales.dtype() == DataType::kFloat32 &&
           "`ScaledMmW8a8` requires fp32 scales");
    if (bias) {
      assert(bias->numel() == out.size(1) && bias->dtype() == out.dtype() &&
             "`ScaledMmW8a8` requires `bias` of shape `[out]` matching the "
             "output dtype");
    }
    assert(out.device() == a.device() && out.device() == b.device() &&
           out.device() == a_scales.device() &&
           out.device() == b_scales.device() &&
           (!bias || bias->device() == out.device()) &&
           "`ScaledMmW8a8` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SCALED_MM_W8A8_H_
