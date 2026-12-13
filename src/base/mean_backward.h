#ifndef INFINI_OPS_BASE_MEAN_BACKWARD_H_
#define INFINI_OPS_BASE_MEAN_BACKWARD_H_

#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>

#include "common/op_utils/validation.h"
#include "operator.h"

namespace infini::ops {

class MeanBackward : public Operator<MeanBackward> {
 public:
  MeanBackward(const Tensor grad_output, const int64_t dim, const bool keepdim,
               Tensor grad_input)
      : MeanBackward{grad_output, std::vector<int64_t>{dim}, keepdim,
                     grad_input} {}

  MeanBackward(const Tensor grad_output,
               const std::optional<std::vector<int64_t>> dim,
               const bool keepdim, Tensor grad_input)
      : grad_output_shape_{grad_output.shape()},
        grad_output_strides_{grad_output.strides()},
        grad_output_type_{grad_output.dtype()},
        grad_input_shape_{grad_input.shape()},
        grad_input_strides_{grad_input.strides()},
        grad_input_type_{grad_input.dtype()},
        expanded_shape_(grad_input_shape_.begin(), grad_input_shape_.end()),
        device_index_{grad_input.device().index()} {
    validation::AssertSameDevice({grad_output, grad_input});
    assert(validation::IsFloatingPoint(grad_output_type_) &&
           validation::IsFloatingPoint(grad_input_type_) &&
           "Mean gradients require floating-point tensors.");

    const auto rank = grad_input.ndim();
    std::vector<bool> reduced(rank, !dim || dim->empty());
    if (dim && !dim->empty()) {
      if (rank == 0) {
        assert(dim->size() == 1 && (dim->front() == 0 || dim->front() == -1) &&
               "A scalar mean accepts only dimension 0 or -1.");
      } else {
        for (auto axis : *dim) {
          axis = validation::NormalizeDim(axis, rank);
          assert(!reduced[axis] && "Mean dimensions must be unique.");
          reduced[axis] = true;
        }
      }
    }

    Tensor::Shape expected_shape;
    for (Tensor::Size axis = 0; axis < rank; ++axis) {
      if (reduced[axis]) {
        count_ *= static_cast<double>(grad_input_shape_[axis]);
        expanded_shape_[axis] = 1;
      }
      if (!reduced[axis] || keepdim) {
        expected_shape.push_back(expanded_shape_[axis]);
      }
    }
    assert(grad_output_shape_ == expected_shape &&
           "Mean backward output gradient shape does not match the reduction.");
  }

  virtual void operator()(const Tensor grad_output, const int64_t dim,
                          const bool keepdim, Tensor grad_input) const = 0;

  virtual void operator()(const Tensor grad_output,
                          const std::optional<std::vector<int64_t>> dim,
                          const bool keepdim, Tensor grad_input) const = 0;

 protected:
  Tensor::Shape grad_output_shape_;

  Tensor::Strides grad_output_strides_;

  DataType grad_output_type_;

  Tensor::Shape grad_input_shape_;

  Tensor::Strides grad_input_strides_;

  DataType grad_input_type_;

  std::vector<int64_t> expanded_shape_;

  double count_{1.0};

  int device_index_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MEAN_BACKWARD_H_
