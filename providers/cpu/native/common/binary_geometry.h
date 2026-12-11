#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
struct BinaryLayout {
  const std::size_t *shape;
  const std::ptrdiff_t *input_strides, *other_strides, *out_strides;
  bool input_contiguous, other_contiguous, out_contiguous;
};

class BinaryGeometry {
 public:
  BinaryGeometry(const Tensor &input, const Tensor &other, const Tensor &out)
      : out_(out),
        input_strides_(broadcast(input, out.ndim())),
        other_strides_(broadcast(other, out.ndim())),
        elements_(out.numel()),
        input_contiguous_(input.shape() == out.shape() && input.IsContiguous()),
        other_contiguous_(other.shape() == out.shape() && other.IsContiguous()),
        out_contiguous_(out.IsContiguous()) {}

  std::size_t elements() const { return elements_; }
  std::size_t rank() const { return out_.shape.size(); }
  DataType dtype() const { return out_.dtype; }

  BinaryLayout layout() const {
    return {out_.shape.data(), input_strides_.data(), other_strides_.data(), out_.strides.data(),
            input_contiguous_, other_contiguous_, out_contiguous_};
  }

 private:
  static Tensor::Strides broadcast(const Tensor &tensor, std::size_t rank) {
    Tensor::Strides strides(rank, 0);
    const auto leading = rank - tensor.ndim();
    for (std::size_t i = 0; i < tensor.ndim(); ++i)
      strides[leading + i] = tensor.size(i) == 1 ? 0 : tensor.stride(i);
    return strides;
  }

  const TensorMetadata out_;
  const Tensor::Strides input_strides_, other_strides_;
  const std::size_t elements_;
  const bool input_contiguous_, other_contiguous_, out_contiguous_;
};
} // namespace infini::ops::cpu
