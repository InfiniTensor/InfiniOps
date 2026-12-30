#ifndef INFINI_OPS_BASE_DIV_H_
#define INFINI_OPS_BASE_DIV_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

class Div : public Operator<Div> {
 public:
  Div(const Tensor input, const Tensor other, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{input.dtype()},
        other_type_{other.dtype()},
        out_type_{out.dtype()},
        input_shape_{out.shape()},
        other_shape_{out.shape()},
        out_shape_{out.shape()},
        input_strides_{BroadcastStrides(input, out)},
        other_strides_{BroadcastStrides(other, out)},
        out_strides_{out.strides()},
        is_input_contiguous_{input.shape() == out.shape() &&
                             input.IsContiguous()},
        is_other_contiguous_{other.shape() == out.shape() &&
                             other.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()},
        device_index_{out.device().index()} {
    assert(!out.HasBroadcastDim() &&
           "the output of `Div` should NOT have broadcasted dim!");
    assert(input_type_ == other_type_ && other_type_ == out_type_ &&
           "operator `Div` requires all input and output Tensors to have the "
           "same dtype");
    ValidateBroadcast(input, other, out);
  }

  Div(const Tensor input, const Tensor other,
      const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, out) {
    rounding_mode_ = rounding_mode;
  }

  /// \deprecated Use the explicit-output constructor. This constructor will
  /// be removed in a future release.
  [[deprecated("Use the explicit-output constructor instead.")]]
  Div(Tensor input, const Tensor other)
      : Div(input, other, input) {}

  /// \deprecated Use the explicit-output constructor. This constructor will
  /// be removed in a future release.
  [[deprecated("Use the explicit-output constructor instead.")]]
  Div(Tensor input, const Tensor other,
      const std::optional<std::string> rounding_mode)
      : Div(input, other, rounding_mode, input) {}

  Div(const Tensor input, const double other, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{input.dtype()},
        other_type_{input.dtype()},
        out_type_{out.dtype()},
        input_shape_{out.shape()},
        other_shape_{out.shape()},
        out_shape_{out.shape()},
        input_strides_{BroadcastStrides(input, out)},
        other_strides_(out.ndim(), 0),
        out_strides_{out.strides()},
        is_input_contiguous_{input.shape() == out.shape() &&
                             input.IsContiguous()},
        is_other_contiguous_{true},
        is_out_contiguous_{out.IsContiguous()},
        other_{other},
        device_index_{out.device().index()} {}

  Div(const Tensor input, const double other,
      const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, out) {
    rounding_mode_ = rounding_mode;
  }

  virtual void operator()(const Tensor input, const Tensor other,
                          Tensor out) const = 0;

  virtual void operator()(const Tensor input, const Tensor other,
                          const std::optional<std::string> rounding_mode,
                          Tensor out) const = 0;

  /// \deprecated Use the explicit-output overload. This overload will
  /// be removed in a future release.
  [[deprecated("Use `operator()(input, other, out)` instead.")]]
  virtual void operator()(Tensor input, const Tensor other) const = 0;

  /// \deprecated Use the explicit-output overload. This overload will
  /// be removed in a future release.
  [[deprecated("Use `operator()(input, other, out)` instead.")]]
  virtual void operator()(
      Tensor input, const Tensor other,
      const std::optional<std::string> rounding_mode) const = 0;

  virtual void operator()(const Tensor input, const double other,
                          Tensor out) const = 0;

  virtual void operator()(const Tensor input, const double other,
                          const std::optional<std::string> rounding_mode,
                          Tensor out) const = 0;

 protected:
  static Tensor::Strides BroadcastStrides(const Tensor input,
                                          const Tensor out) {
    assert(input.ndim() <= out.ndim() &&
           "operator `Div` input rank must not exceed output rank");
    Tensor::Strides strides(out.ndim(), 0);
    auto offset = out.ndim() - input.ndim();

    for (Tensor::Size i = 0; i < input.ndim(); ++i) {
      auto out_dim = i + offset;
      assert((input.size(i) == 1 || input.size(i) == out.size(out_dim)) &&
             "operator `Div` input shape is not broadcast-compatible with "
             "output shape");
      strides[out_dim] = input.size(i) == 1 ? 0 : input.stride(i);
    }

    return strides;
  }

  static void ValidateBroadcast(const Tensor input, const Tensor other,
                                const Tensor out) {
    for (Tensor::Size i = 0; i < out.ndim(); ++i) {
      auto input_dim = i < out.ndim() - input.ndim()
                           ? 1
                           : input.size(i + input.ndim() - out.ndim());
      auto other_dim = i < out.ndim() - other.ndim()
                           ? 1
                           : other.size(i + other.ndim() - out.ndim());
      const auto broadcast_dim = input_dim == 1 ? other_dim : input_dim;
      assert(out.size(i) == broadcast_dim &&
             "operator `Div` output shape must equal the broadcasted input "
             "shape");
    }
  }

  Tensor::Size ndim_{0};
  Tensor::Size output_size_{0};

  const DataType input_type_;
  const DataType other_type_;
  const DataType out_type_;

  Tensor::Shape input_shape_;
  Tensor::Shape other_shape_;
  Tensor::Shape out_shape_;

  Tensor::Strides input_strides_;
  Tensor::Strides other_strides_;
  Tensor::Strides out_strides_;

  bool is_input_contiguous_{false};
  bool is_other_contiguous_{false};
  bool is_out_contiguous_{false};

  std::optional<std::string> rounding_mode_{};
  double other_{};
  int device_index_{0};
};

}  // namespace infini::ops

#endif
