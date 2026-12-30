#ifndef INFINI_OPS_NINETOOTHED_FUSED_ADD_LAYER_NORM_H_
#define INFINI_OPS_NINETOOTHED_FUSED_ADD_LAYER_NORM_H_

#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/fused_add_layer_norm.h"
#include "data_type.h"
#include "fused_add_layer_norm/infini_ops_ninetoothed_fused_add_layer_norm.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
class Operator<FusedAddLayerNorm, Device::Type::kNvidia, 9>
    : public FusedAddLayerNorm {
 public:
  using FusedAddLayerNorm::FusedAddLayerNorm;
  using FusedAddLayerNorm::operator();

  static bool supports(Tensor input, Tensor residual, const Tensor weight,
                       const std::optional<Tensor> bias, float) {
    if (input.ndim() < 2 || input.ndim() > 4) {
      return false;
    }
    if (input.size(-1) == 0 || input.size(-1) > 2048) {
      return false;
    }
    if (input.shape() != residual.shape()) {
      return false;
    }
    if (input.dtype() != residual.dtype() || input.dtype() != weight.dtype()) {
      return false;
    }
    if (weight.ndim() != 1 || weight.size(0) != input.size(-1)) {
      return false;
    }
    if (bias.has_value() &&
        (bias->ndim() != 1 || bias->size(0) != input.size(-1) ||
         bias->dtype() != input.dtype())) {
      return false;
    }
    if (input.stride(-1) != 1 || residual.stride(-1) != 1) {
      return false;
    }
    return ninetoothed::DataTypeIndex(input.dtype()) >= 0;
  }

  void operator()(Tensor input, Tensor residual, const Tensor weight,
                  const std::optional<Tensor> bias,
                  float epsilon) const override {
    if (input.numel() == 0) {
      return;
    }
    assert((input.ndim() == 2 || input.ndim() == 3 || input.ndim() == 4) &&
           "NineToothed `FusedAddLayerNorm` currently supports rank-2, rank-3, "
           "and rank-4 tensors");
    assert(input.dtype() == weight.dtype() &&
           "NineToothed `FusedAddLayerNorm` requires `input` and `weight` to "
           "have the same dtype");

    std::vector<std::uint64_t> weight_sizes;
    std::vector<std::int64_t> weight_strides;
    std::vector<std::int64_t> bias_strides;
    double eps_value = static_cast<double>(epsilon);
    std::int64_t num_normalized_elements =
        static_cast<std::int64_t>(input.size(-1));
    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};

    weight_sizes.assign(input.shape().begin(), input.shape().end());
    weight_strides.assign(input.ndim(), 0);
    weight_strides.back() =
        weight.strides().empty() ? 1 : weight.strides().back();
    bias_strides.assign(input.ndim(), 0);
    if (bias.has_value()) {
      bias_strides.back() =
          bias->strides().empty() ? 1 : bias->strides().back();
    }

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `FusedAddLayerNorm` supports only float16, bfloat16, "
           "and float32");

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor residual_tensor(residual);
    ninetoothed::Tensor weight_tensor(const_cast<void*>(weight.data()),
                                      weight_sizes.data(),
                                      weight_strides.data());
    ninetoothed::Tensor bias_tensor(bias.has_value()
                                        ? const_cast<void*>(bias->data())
                                        : const_cast<void*>(input.data()),
                                    weight_sizes.data(), bias_strides.data());
    int32_t has_bias_value = bias.has_value() ? 1 : 0;
    ninetoothed::Tensor has_bias_tensor(has_bias_value, empty_shape,
                                        empty_strides);
    ninetoothed::Tensor eps_tensor(eps_value, empty_shape, empty_strides);
    ninetoothed::Tensor num_normalized_elements_tensor(
        num_normalized_elements, empty_shape, empty_strides);

    // NOTE(verify-on-gpu): public tensor order mirrors
    // `fused_add_layer_norm/build.py`'s premake (input, residual, weight,
    // bias, has_bias, eps, num_normalized_elements); the trailing runtime
    // arguments mirror the non-meta configuration entries (ndim, dtype).
    auto result = launch_infini_ops_ninetoothed_fused_add_layer_norm(
        static_cast<NineToothedStream>(stream_), input_tensor, residual_tensor,
        weight_tensor, bias_tensor, has_bias_tensor, eps_tensor,
        num_normalized_elements_tensor, static_cast<int>(input.ndim()),
        dtype_index);
    assert(result == 0 && "NineToothed `FusedAddLayerNorm` launch failed");
  }
};

}  // namespace infini::ops

#endif
