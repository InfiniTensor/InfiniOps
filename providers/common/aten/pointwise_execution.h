#pragma once
#include <ATen/ATen.h>
#include <utility>

namespace infini::ops::aten {
inline void relu(at::Tensor &out, const at::Tensor &input) { at::relu_out(out, input); }
inline void sigmoid(at::Tensor &out, const at::Tensor &input) { at::sigmoid_out(out, input); }
inline void silu(at::Tensor &out, const at::Tensor &input) { at::silu_out(out, input); }
template <class Approximation>
inline void gelu(at::Tensor &out, const at::Tensor &input, const Approximation &approximate) {
  at::gelu_out(out, input, approximate);
}
template <class Other>
inline void mul_out(at::Tensor &out, const at::Tensor &input, const Other &other) {
  at::mul_out(out, input, other);
}
template <class Other>
inline void copy_then_mul(at::Tensor &out, const at::Tensor &input, const Other &other) {
  out.copy_(input);
  out.mul_(other);
}
template <class Output, class Value>
inline void fill(Output &&out, const Value &value) { std::forward<Output>(out).fill_(value); }
template <class Value>
inline void copy_then_fill(at::Tensor &out, const at::Tensor &input, const Value &value) {
  out.copy_(input);
  fill(out, value);
}
} // namespace infini::ops::aten
