#ifndef INFINI_OPS_BASE_FUSED_ADD_LAYER_NORM_H_
#define INFINI_OPS_BASE_FUSED_ADD_LAYER_NORM_H_

#include <cstddef>
#include <optional>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Fused add + LayerNorm over the last dimension. In-place contract mirrors
// `FusedAddRmsNorm`: on completion, `residual` holds the (rounded) elementwise
// sum of the original `input` and `residual`, and `input` holds the normalized
// result. Statistics are computed from the rounded sum written back to
// `residual` (see the design doc, appendix B.3).
class FusedAddLayerNorm : public Operator<FusedAddLayerNorm> {
 public:
  static constexpr bool kAutomaticDefault = true;

  FusedAddLayerNorm(Tensor input, Tensor residual, const Tensor weight,
                    const std::optional<Tensor> bias, float epsilon)
      : input_strides_{input.strides()},
        residual_strides_{residual.strides()},
        epsilon_{epsilon},
        dim_{input.size(-1)},
        num_tokens_{dim_ == 0 ? 0 : input.numel() / dim_} {
    assert(input.ndim() >= 2 &&
           "`FusedAddLayerNorm` requires `input` to have at least 2 "
           "dimensions");
    assert(dim_ > 0 &&
           "`FusedAddLayerNorm` requires a non-empty normalized dimension");
    assert(input.shape() == residual.shape() &&
           "`FusedAddLayerNorm` requires `input` and `residual` to have the "
           "same shape");
    assert(input.dtype() == residual.dtype() &&
           "`FusedAddLayerNorm` requires `input` and `residual` to have the "
           "same dtype");
    assert(input.stride(-1) == 1 &&
           "`FusedAddLayerNorm` requires the last dimension of `input` to be "
           "contiguous");
    assert(residual.stride(-1) == 1 &&
           "`FusedAddLayerNorm` requires the last dimension of `residual` to "
           "be contiguous");

    for (Tensor::Size i = 0; i + 2 < input.ndim(); ++i) {
      assert(input.stride(i) == input.size(i + 1) * input.stride(i + 1) &&
             "`FusedAddLayerNorm` requires `input` rows to have a uniform "
             "stride");
      assert(residual.stride(i) ==
                 residual.size(i + 1) * residual.stride(i + 1) &&
             "`FusedAddLayerNorm` requires `residual` rows to have a uniform "
             "stride");
    }

    assert(weight.ndim() == 1 && weight.size(0) == dim_ &&
           "`FusedAddLayerNorm` requires 1D `weight` with size equal to the "
           "normalized dimension");
    assert(weight.dtype() == input.dtype() &&
           "`FusedAddLayerNorm` requires `input` and `weight` to have the "
           "same dtype");
    assert(weight.stride(0) == 1 &&
           "`FusedAddLayerNorm` requires `weight` to be contiguous");

    if (bias.has_value()) {
      assert(bias->ndim() == 1 && bias->size(0) == dim_ &&
             "`FusedAddLayerNorm` requires 1D `bias` with size equal to the "
             "normalized dimension");
      assert(bias->dtype() == input.dtype() &&
             "`FusedAddLayerNorm` requires `input` and `bias` to have the "
             "same dtype");
      assert(bias->stride(0) == 1 &&
             "`FusedAddLayerNorm` requires `bias` to be contiguous");
    }
  }

  virtual void operator()(Tensor input, Tensor residual, const Tensor weight,
                          const std::optional<Tensor> bias,
                          float epsilon) const = 0;

 protected:
  Tensor::Strides input_strides_;

  Tensor::Strides residual_strides_;

  float epsilon_{};

  Tensor::Size dim_{0};

  Tensor::Size num_tokens_{0};
};

}  // namespace infini::ops

#endif
