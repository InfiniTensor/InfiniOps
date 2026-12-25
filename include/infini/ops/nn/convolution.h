#pragma once

#include <infini/ops/contracts/convolution.h>
#include <array>

namespace infini::ops::nn {

// Rank is a restriction. Group count, sampling grid and padding are independent
// axes of the same operation. Scalar options expand before validation and tuning.
template<std::size_t D> struct Axes {
  static_assert(D >= 1 && D <= 3);
  std::array<std::int64_t, D> values;
  Axes(std::int64_t uniform) { values.fill(uniform); }
  Axes(std::array<std::int64_t, D> axes) : values(axes) {}
  std::vector<std::int64_t> expand() const { return {values.begin(), values.end()}; }
};

template<std::size_t D> struct ConvOptions {
  Axes<D> stride = 1;
  Axes<D> padding = 0;
  Axes<D> dilation = 1;
  std::int64_t groups = 1;

  contracts::Convolution::Attrs canonical() const {
    return {stride.expand(), padding.expand(), dilation.expand(), groups};
  }
};

using ConvArgs = contracts::Convolution::Args;

template<std::size_t D>
inline auto prepare_conv(const Context &ctx, const ConvArgs &args, ConvOptions<D> options = {},
                         const Policy &policy = {}) {
  return functional::prepare_convolution_args(ctx, args, options.canonical(), policy);
}

template<std::size_t D>
inline void conv(const Context &ctx, const Tensor &input, const Tensor &weight, const Tensor &out,
                 const std::optional<Tensor> &bias = {}, ConvOptions<D> options = {},
                 const Policy &policy = {}) {
  functional::convolution_args(ctx, {input, weight, bias, out}, options.canonical(), policy);
}

inline void conv1d(const Context &ctx, const Tensor &input, const Tensor &weight, const Tensor &out,
                   const std::optional<Tensor> &bias = {}, ConvOptions<1> options = {},
                   const Policy &policy = {}) {
  conv<1>(ctx, input, weight, out, bias, options, policy);
}
inline void conv2d(const Context &ctx, const Tensor &input, const Tensor &weight, const Tensor &out,
                   const std::optional<Tensor> &bias = {}, ConvOptions<2> options = {},
                   const Policy &policy = {}) {
  conv<2>(ctx, input, weight, out, bias, options, policy);
}
inline void conv3d(const Context &ctx, const Tensor &input, const Tensor &weight, const Tensor &out,
                   const std::optional<Tensor> &bias = {}, ConvOptions<3> options = {},
                   const Policy &policy = {}) {
  conv<3>(ctx, input, weight, out, bias, options, policy);
}
} // namespace infini::ops::nn
