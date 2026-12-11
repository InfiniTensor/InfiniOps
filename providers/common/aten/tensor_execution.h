#pragma once
#include <ATen/ATen.h>
#include <cstdint>

namespace infini::ops::aten {
template <class Inputs>
inline void cat_out(at::Tensor &out, const Inputs &inputs, std::int64_t dim) { at::cat_out(out, inputs, dim); }
inline void copy(at::Tensor &out, const at::Tensor &input) { out.copy_(input); }
} // namespace infini::ops::aten
