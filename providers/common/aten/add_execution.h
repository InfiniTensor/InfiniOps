#pragma once
#include <ATen/ATen.h>

namespace infini::ops::aten {
inline void add(at::Tensor &out, const at::Tensor &input,
                const at::Tensor &other, const at::Scalar &alpha) {
  at::add_out(out, input, other, alpha);
}
} // namespace infini::ops::aten
