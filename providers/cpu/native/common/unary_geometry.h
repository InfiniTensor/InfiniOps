#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
struct UnaryLayout {
  const std::size_t *input_shape, *out_shape;
  const std::ptrdiff_t *input_strides, *out_strides;
  std::size_t elements, rank;
  bool input_contiguous, out_contiguous;
};

class UnaryGeometry {
 public:
  UnaryGeometry(const Tensor &input, const Tensor &out)
      : input_(input), out_(out), elements_(out.numel()),
        input_contiguous_(input.IsContiguous()), out_contiguous_(out.IsContiguous()) {}

  DataType dtype() const { return out_.dtype; }

  UnaryLayout layout() const {
    return {input_.shape.data(), out_.shape.data(), input_.strides.data(), out_.strides.data(),
            elements_, out_.shape.size(), input_contiguous_, out_contiguous_};
  }

 private:
  const TensorMetadata input_, out_;
  const std::size_t elements_;
  const bool input_contiguous_, out_contiguous_;
};
} // namespace infini::ops::cpu
