#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cambricon {

// The public contract validates shape and broadcasting before preparation.
struct BinaryGeometry {
  // A broadcast input can be contiguous in its own shape. Only use the
  // linear kernel when both operands cover exactly the output shape.
  template <class InputShape, class OutputShape>
  static bool linear(const InputShape &input, const InputShape &other, const OutputShape &out,
                     bool input_contiguous, bool other_contiguous, bool out_contiguous) {
    return input_contiguous && other_contiguous && out_contiguous && input == out && other == out;
  }

  BinaryGeometry(const Tensor &input, const Tensor &other, const Tensor &out)
      : shape(out.shape()), out_strides(out.strides()),
        input_strides(broadcast_strides(input, shape.size())),
        other_strides(broadcast_strides(other, shape.size())), elements(out.numel()),
        out_contiguous(out.IsContiguous()),
        fast_path(linear(input.shape(), other.shape(), shape,
                         input.IsContiguous(), other.IsContiguous(), out_contiguous)) {}

  Tensor::Shape shape;
  Tensor::Strides out_strides, input_strides, other_strides;
  std::size_t elements;
  bool out_contiguous, fast_path;

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, std::size_t rank) {
    Tensor::Strides strides(rank, 0);
    const auto offset = rank - input.ndim();
    for (std::size_t axis = 0; axis < input.ndim(); ++axis)
      if (input.size(axis) != 1)
        strides[offset + axis] = input.stride(axis);
    return strides;
  }
};

} // namespace infini::ops::cambricon
