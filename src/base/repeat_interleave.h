#ifndef INFINI_OPS_BASE_REPEAT_INTERLEAVE_H_
#define INFINI_OPS_BASE_REPEAT_INTERLEAVE_H_

#include <cassert>
#include <cstdint>
#include <optional>

#include "common/op_utils/repeat_interleave.h"
#include "operator.h"

namespace infini::ops {

class RepeatInterleave : public Operator<RepeatInterleave> {
 public:
  RepeatInterleave(const Tensor input, const int64_t repeats, const int64_t dim,
                   Tensor out)
      : RepeatInterleave{input, repeats, dim, std::nullopt, out} {}

  RepeatInterleave(const Tensor input, const int64_t repeats,
                   const std::optional<int64_t> dim,
                   const std::optional<int64_t> output_size, Tensor out)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        input_type_{input.dtype()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        out_type_{out.dtype()},
        dim_{detail::NormalizeRepeatInterleaveDim(dim, input.ndim())},
        input_size_{detail::RepeatInterleaveInputSize(input, dim_)},
        output_size_{detail::ValidateRepeatInterleaveOutput(input, out, dim_)},
        device_index_{out.device().index()} {
    detail::AssertUniformRepeats(repeats, input_size_, output_size_);
    assert((!output_size || *output_size == output_size_) &&
           "The output size hint must match the output buffer.");
  }

  RepeatInterleave(const Tensor input, const Tensor repeats,
                   const std::optional<int64_t> dim,
                   const std::optional<int64_t> output_size, Tensor out)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        input_type_{input.dtype()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        out_type_{out.dtype()},
        repeats_shape_{repeats.shape()},
        repeats_strides_{repeats.strides()},
        repeats_type_{repeats.dtype()},
        dim_{detail::NormalizeRepeatInterleaveDim(dim, input.ndim())},
        input_size_{detail::RepeatInterleaveInputSize(input, dim_)},
        output_size_{detail::ValidateRepeatInterleaveOutput(input, out, dim_)},
        device_index_{out.device().index()} {
    detail::AssertTensorRepeats(repeats, input, input_size_);
    assert((!output_size || *output_size == output_size_) &&
           "The output size hint must match the output buffer.");
  }

  virtual void operator()(const Tensor input, const int64_t repeats,
                          const int64_t dim, Tensor out) const = 0;

  virtual void operator()(const Tensor input, const int64_t repeats,
                          const std::optional<int64_t> dim,
                          const std::optional<int64_t> output_size,
                          Tensor out) const = 0;

  virtual void operator()(const Tensor input, const Tensor repeats,
                          const std::optional<int64_t> dim,
                          const std::optional<int64_t> output_size,
                          Tensor out) const = 0;

 protected:
  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType input_type_;

  Tensor::Shape out_shape_;

  Tensor::Strides out_strides_;

  DataType out_type_;

  Tensor::Shape repeats_shape_{};

  Tensor::Strides repeats_strides_{};

  DataType repeats_type_{};

  std::optional<int64_t> dim_{};

  int64_t input_size_{0};

  int64_t output_size_{0};

  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_REPEAT_INTERLEAVE_H_
