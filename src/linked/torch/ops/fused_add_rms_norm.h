#ifndef INFINI_OPS_LINKED_TORCH_OPS_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_LINKED_TORCH_OPS_FUSED_ADD_RMS_NORM_H_

#include <optional>
#include <utility>

#include "base/fused_add_rms_norm.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchFusedAddRmsNorm : public ::infini::ops::FusedAddRmsNorm {
 public:
  TorchFusedAddRmsNorm(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float epsilon)
      : ::infini::ops::FusedAddRmsNorm{input, residual, weight, epsilon},
        input_shape_{input.shape().begin(), input.shape().end()},
        input_strides_{input.strides().begin(), input.strides().end()},
        input_type_{input.dtype()},
        residual_shape_{residual.shape().begin(), residual.shape().end()},
        residual_strides_{residual.strides().begin(), residual.strides().end()},
        residual_type_{residual.dtype()},
        weight_shape_{weight ? Tensor::Shape{weight->shape().begin(),
                                             weight->shape().end()}
                             : Tensor::Shape{}},
        weight_strides_{weight ? Tensor::Strides{weight->strides().begin(),
                                                 weight->strides().end()}
                               : Tensor::Strides{}},
        weight_type_{weight ? weight->dtype() : DataType::kFloat32},
        device_index_{input.device().index()} {}

  using ::infini::ops::FusedAddRmsNorm::operator();

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};

    auto at_input = ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(input.data()), input_shape_, input_strides_,
        input_type_, device_index_);
    auto at_residual = ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(residual.data()), residual_shape_, residual_strides_,
        residual_type_, device_index_);

    at::Tensor at_weight;
    if (weight) {
      at_weight = ToAtenTensor<Backend::kDeviceType>(
          const_cast<void*>(weight->data()), weight_shape_, weight_strides_,
          weight_type_, device_index_);
    } else {
      at_weight = at::ones(input_shape_.back(), at_input.options());
    }

    Backend::Call(at_input, at_residual, at_weight, epsilon);
  }

 private:
  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType input_type_;

  Tensor::Shape residual_shape_;

  Tensor::Strides residual_strides_;

  DataType residual_type_;

  Tensor::Shape weight_shape_;

  Tensor::Strides weight_strides_;

  DataType weight_type_;

  int device_index_{0};
};

}  // namespace infini::ops::linked::torch

#endif  // INFINI_OPS_LINKED_TORCH_OPS_FUSED_ADD_RMS_NORM_H_
