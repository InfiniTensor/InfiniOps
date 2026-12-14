#ifndef INFINI_OPS_BASE_SPLIT_H_
#define INFINI_OPS_BASE_SPLIT_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/op_utils/validation.h"
#include "operator.h"

namespace infini::ops {

class Split : public Operator<Split> {
 public:
  static bool supports(const Tensor& input, int64_t split_size, int64_t dim,
                       const std::vector<Tensor>& outs) {
    if (!IsValidDim(input, dim) || split_size < 0) return false;

    const auto axis_size = static_cast<int64_t>(
        input.size(validation::NormalizeDim(dim, input.ndim())));
    if (axis_size == 0) return outs.size() == 1;
    return split_size > 0 &&
           outs.size() ==
               static_cast<std::size_t>(1 + (axis_size - 1) / split_size);
  }

  static bool supports(const Tensor& input,
                       const std::vector<int64_t>& split_sizes, int64_t dim,
                       const std::vector<Tensor>& outs) {
    return IsValidDim(input, dim) && split_sizes.size() == outs.size();
  }

  Split(const Tensor input, const int64_t split_size, const int64_t dim,
        std::vector<Tensor> outs)
      : Split{input, UniformSizes(input, split_size, dim, outs), dim,
              std::move(outs)} {}

  Split(const Tensor input, std::vector<int64_t> split_sizes, const int64_t dim,
        std::vector<Tensor> outs)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        dtype_{input.dtype()},
        split_sizes_{std::move(split_sizes)},
        dim_{dim},
        device_index_{input.device().index()} {
    const bool supported = supports(input, split_sizes_, dim, outs);
    assert(supported && "`Split` dimension or output count is invalid.");
    if (!supported) return;

    dim_ = validation::NormalizeDim(dim, input.ndim());
    auto remaining = static_cast<int64_t>(input.size(dim_));
    for (std::size_t i = 0; i < outs.size(); ++i) {
      const auto& out = outs[i];
      const auto size = split_sizes_[i];
      validation::AssertSameDevice({input, out});
      assert(size >= 0 && size <= remaining &&
             "Split section length is out of range.");
      remaining -= size;

      auto expected_shape = input_shape_;
      expected_shape[dim_] = size;
      assert(out.dtype() == dtype_ && out.shape() == expected_shape &&
             "Split output metadata mismatch.");
      out_shapes_.emplace_back(out.shape());
      out_strides_.emplace_back(out.strides());
    }
    assert(remaining == 0 &&
           "Split section lengths must cover the input axis.");
  }

  // Split writes each slice into its caller-provided output buffer.
  virtual void operator()(const Tensor input, const int64_t split_size,
                          const int64_t dim,
                          std::vector<Tensor> outs) const = 0;

  virtual void operator()(const Tensor input, std::vector<int64_t> split_sizes,
                          const int64_t dim,
                          std::vector<Tensor> outs) const = 0;

 protected:
  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType dtype_;

  std::vector<int64_t> split_sizes_;

  int64_t dim_;

  int device_index_;

  std::vector<Tensor::Shape> out_shapes_;

  std::vector<Tensor::Strides> out_strides_;

 private:
  static bool IsValidDim(const Tensor& input, int64_t dim) {
    const auto rank = static_cast<int64_t>(input.ndim());
    return dim >= -rank && dim < rank;
  }

  static std::vector<int64_t> UniformSizes(const Tensor& input,
                                           int64_t split_size, int64_t dim,
                                           const std::vector<Tensor>& outs) {
    const bool supported = supports(input, split_size, dim, outs);
    assert(supported && "`Split` size, dimension, or output count is invalid.");
    if (!supported) return {};

    const auto axis_size = static_cast<int64_t>(
        input.size(validation::NormalizeDim(dim, input.ndim())));
    std::vector<int64_t> sizes(outs.size());
    auto remaining = axis_size;
    for (auto& size : sizes) {
      size = std::min(remaining, split_size);
      remaining -= size;
    }
    return sizes;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SPLIT_H_
