#ifndef INFINI_OPS_BASE_MASKED_FILL_BACKWARD_H_
#define INFINI_OPS_BASE_MASKED_FILL_BACKWARD_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "common/op_utils/validation.h"
#include "operator.h"

namespace infini::ops {

class MaskedFillBackward : public Operator<MaskedFillBackward> {
 public:
  MaskedFillBackward(const Tensor grad_output, const Tensor mask,
                     Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        mask_shape_{mask.shape()},
        mask_strides_{mask.strides()},
        mask_type_{mask.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        device_index_{grad_input.device().index()} {
    validation::AssertSameDevice({grad_output, mask, grad_input});
    assert(
        grad_output_type_ == grad_input_type_ &&
        "`MaskedFillBackward` requires grad_output/grad_input dtype to match");
    assert(mask_type_ == DataType::kBool &&
           "`MaskedFillBackward` requires a bool `mask`");
    assert(validation::IsBroadcastShape(grad_input_shape_, mask_shape_,
                                        grad_output_shape_) &&
           "`MaskedFillBackward` requires grad_output shape to equal the "
           "broadcast shape of grad_input and mask");
  }

  virtual void operator()(const Tensor grad_output, const Tensor mask,
                          Tensor grad_input) const = 0;

  MaskedFillBackward(const Tensor grad_output, const Tensor mask,
                     Tensor grad_input, Tensor grad_value)
      : MaskedFillBackward{grad_output, mask, grad_input} {
    validation::AssertSameDevice({grad_input, grad_value});
    assert(grad_value.ndim() == 0 &&
           validation::IsFloatingPoint(grad_value.dtype()) &&
           "A tensor fill value requires a scalar floating-point gradient.");
    grad_value_type_ = grad_value.dtype();
  }

  virtual void operator()(const Tensor grad_output, const Tensor mask,
                          Tensor grad_input, Tensor grad_value) const = 0;

 protected:
  Tensor::Shape grad_output_shape_;

  Tensor::Strides grad_output_strides_;

  DataType grad_output_type_;

  Tensor::Shape mask_shape_;

  Tensor::Strides mask_strides_;

  DataType mask_type_;

  Tensor::Shape grad_input_shape_;

  Tensor::Strides grad_input_strides_;

  DataType grad_input_type_;

  DataType grad_value_type_{};

  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MASKED_FILL_BACKWARD_H_
