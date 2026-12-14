#ifndef INFINI_OPS_BASE_RSQRT_BACKWARD_H_
#define INFINI_OPS_BASE_RSQRT_BACKWARD_H_

#include <cassert>

#include "common/op_utils/validation.h"
#include "operator.h"

namespace infini::ops {

class RsqrtBackward : public Operator<RsqrtBackward> {
 public:
  RsqrtBackward(const Tensor grad_output, const Tensor input, Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        input_shape_{input.shape()},
        input_strides_{input.strides()},
        input_type_{input.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        device_index_{grad_input.device().index()} {
    validation::AssertSameDevice({grad_output, input, grad_input});
    assert(input.shape() == grad_output.shape() &&
           grad_output.shape() == grad_input.shape() &&
           "`RsqrtBackward` requires matching shapes");
    assert(input_type_ == grad_output_type_ &&
           grad_output_type_ == grad_input_type_ &&
           "`RsqrtBackward` requires matching dtypes");
    assert(validation::IsFloatingPoint(input_type_) &&
           "`RsqrtBackward` requires floating point dtypes");
  }

  virtual void operator()(const Tensor grad_output, const Tensor input,
                          Tensor grad_input) const = 0;

 protected:
  Tensor::Shape grad_output_shape_;

  Tensor::Strides grad_output_strides_;

  DataType grad_output_type_;

  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType input_type_;

  Tensor::Shape grad_input_shape_;

  Tensor::Strides grad_input_strides_;

  DataType grad_input_type_;

  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_RSQRT_BACKWARD_H_
