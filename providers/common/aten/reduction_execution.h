#pragma once
#include <ATen/ATen.h>
#include <cstdint>

namespace infini::ops::aten {
template <class Dim>
inline void argmax_out(at::Tensor &out, const at::Tensor &input, const Dim &dim, bool keepdim) {
  at::argmax_out(out, input, dim, keepdim);
}
template <class DType>
inline void softmax_out(at::Tensor &out, const at::Tensor &input, std::int64_t dim, const DType &dtype) {
  at::softmax_out(out, input, dim, dtype);
}
} // namespace infini::ops::aten
