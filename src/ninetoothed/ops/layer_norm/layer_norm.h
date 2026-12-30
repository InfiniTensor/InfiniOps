#ifndef INFINI_OPS_NINETOOTHED_LAYER_NORM_H_
#define INFINI_OPS_NINETOOTHED_LAYER_NORM_H_

#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/layer_norm.h"
#include "data_type.h"
#include "layer_norm/infini_ops_ninetoothed_layer_norm.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kNvidia, 9> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;
  using LayerNorm::operator();

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float,
                       const Tensor out) {
    if (!bias.has_value()) {
      return false;
    }
    if (input.ndim() < 2 || input.ndim() > 4) {
      return false;
    }
    if (input.size(-1) == 0) {
      return false;
    }
    if (input.shape() != out.shape()) {
      return false;
    }
    if (input.dtype() != out.dtype() || input.dtype() != weight.dtype() ||
        bias->dtype() != input.dtype()) {
      return false;
    }
    if (weight.ndim() != 1 || weight.size(0) != input.size(-1)) {
      return false;
    }
    if (bias->ndim() != 1 || bias->size(0) != input.size(-1)) {
      return false;
    }
    return ninetoothed::DataTypeIndex(input.dtype()) >= 0;
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (out.numel() == 0) {
      return;
    }
    assert(bias.has_value() &&
           "NineToothed `LayerNorm` requires a bias tensor (the SigLIP vision "
           "tower LayerNorm always carries an affine bias)");
    assert(input.dtype() == out.dtype() && out.dtype() == weight.dtype() &&
           bias->dtype() == out.dtype() &&
           "operator `LayerNorm` requires all input and output tensors to "
           "have the same dtype");
    assert(input.shape() == out.shape() &&
           "NineToothed `LayerNorm` requires input and output tensors with "
           "the same shape");
    assert(weight.ndim() == 1 && weight.size(-1) == out.size(-1) &&
           "NineToothed `LayerNorm` requires a 1D weight matching the last "
           "dimension");
    assert(bias->ndim() == 1 && bias->size(-1) == out.size(-1) &&
           "NineToothed `LayerNorm` requires a 1D bias matching the last "
           "dimension");
    assert((out.ndim() == 2 || out.ndim() == 3 || out.ndim() == 4) &&
           "NineToothed `LayerNorm` currently supports rank-2, rank-3, and "
           "rank-4 tensors");

    std::vector<std::uint64_t> weight_sizes;
    std::vector<std::int64_t> weight_strides;
    std::vector<std::int64_t> bias_strides;
    double eps_value = static_cast<double>(eps);
    std::int64_t num_normalized_elements =
        static_cast<std::int64_t>(out.size(-1));
    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};

    weight_sizes.assign(out.shape().begin(), out.shape().end());
    weight_strides.assign(out.ndim(), 0);
    weight_strides.back() =
        weight.strides().empty() ? 1 : weight.strides().back();
    bias_strides.assign(out.ndim(), 0);
    bias_strides.back() = bias->strides().empty() ? 1 : bias->strides().back();

    const int dtype_index = ninetoothed::DataTypeIndex(out.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `LayerNorm` supports only float16, bfloat16, and "
           "float32");

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor weight_tensor(const_cast<void*>(weight.data()),
                                      weight_sizes.data(),
                                      weight_strides.data());
    ninetoothed::Tensor bias_tensor(const_cast<void*>(bias->data()),
                                    weight_sizes.data(), bias_strides.data());
    ninetoothed::Tensor eps_tensor(eps_value, empty_shape, empty_strides);
    ninetoothed::Tensor out_tensor(out);
    ninetoothed::Tensor num_normalized_elements_tensor(
        num_normalized_elements, empty_shape, empty_strides);

    // NOTE(verify-on-gpu): public tensor order mirrors `layer_norm/build.py`'s
    // adapted premake (input, weight, bias, eps, output,
    // num_normalized_elements); the trailing runtime arguments mirror the
    // non-meta configuration entries (ndim, dtype).
    auto result = launch_infini_ops_ninetoothed_layer_norm(
        static_cast<NineToothedStream>(stream_), input_tensor, weight_tensor,
        bias_tensor, eps_tensor, out_tensor, num_normalized_elements_tensor,
        static_cast<int>(out.ndim()), dtype_index);

    assert(result == 0 && "NineToothed `LayerNorm` launch failed");
  }
};

}  // namespace infini::ops

#endif
