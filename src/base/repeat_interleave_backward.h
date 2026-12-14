#ifndef INFINI_OPS_BASE_REPEAT_INTERLEAVE_BACKWARD_H_
#define INFINI_OPS_BASE_REPEAT_INTERLEAVE_BACKWARD_H_

#include <cstdint>
#include <optional>

#include "common/op_utils/repeat_interleave.h"
#include "operator.h"

namespace infini::ops {

class RepeatInterleaveBackward : public Operator<RepeatInterleaveBackward> {
 public:
  RepeatInterleaveBackward(const Tensor grad_output, const int64_t dim,
                           Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        dim_{detail::NormalizeRepeatInterleaveDim(dim, grad_input.ndim())},
        input_size_{detail::RepeatInterleaveInputSize(grad_input, dim_)},
        output_size_{detail::ValidateRepeatInterleaveOutput(grad_input,
                                                            grad_output, dim_)},
        device_index_{grad_input.device().index()} {
    const auto repeats = input_size_ == 0 ? 0 : output_size_ / input_size_;
    detail::AssertUniformRepeats(repeats, input_size_, output_size_);
  }

  RepeatInterleaveBackward(const Tensor grad_output, const int64_t repeats,
                           const std::optional<int64_t> dim, Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        dim_{detail::NormalizeRepeatInterleaveDim(dim, grad_input.ndim())},
        input_size_{detail::RepeatInterleaveInputSize(grad_input, dim_)},
        output_size_{detail::ValidateRepeatInterleaveOutput(grad_input,
                                                            grad_output, dim_)},
        device_index_{grad_input.device().index()} {
    detail::AssertUniformRepeats(repeats, input_size_, output_size_);
  }

  RepeatInterleaveBackward(const Tensor grad_output, const Tensor repeats,
                           const std::optional<int64_t> dim, Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        repeats_shape_{repeats.shape()},
        repeats_strides_{repeats.strides()},
        repeats_type_{repeats.dtype()},
        dim_{detail::NormalizeRepeatInterleaveDim(dim, grad_input.ndim())},
        input_size_{detail::RepeatInterleaveInputSize(grad_input, dim_)},
        output_size_{detail::ValidateRepeatInterleaveOutput(grad_input,
                                                            grad_output, dim_)},
        device_index_{grad_input.device().index()} {
    detail::AssertTensorRepeats(repeats, grad_input, input_size_);
  }

  virtual void operator()(const Tensor grad_output, const int64_t dim,
                          Tensor grad_input) const = 0;

  virtual void operator()(const Tensor grad_output, const int64_t repeats,
                          const std::optional<int64_t> dim,
                          Tensor grad_input) const = 0;

  virtual void operator()(const Tensor grad_output, const Tensor repeats,
                          const std::optional<int64_t> dim,
                          Tensor grad_input) const = 0;

 protected:
  Tensor::Shape grad_output_shape_;

  Tensor::Strides grad_output_strides_;

  DataType grad_output_type_;

  Tensor::Shape grad_input_shape_;

  Tensor::Strides grad_input_strides_;

  DataType grad_input_type_;

  Tensor::Shape repeats_shape_{};

  Tensor::Strides repeats_strides_{};

  DataType repeats_type_{};

  std::optional<int64_t> dim_{};

  int64_t input_size_{0};

  int64_t output_size_{0};

  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_REPEAT_INTERLEAVE_BACKWARD_H_
