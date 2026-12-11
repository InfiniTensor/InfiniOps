#pragma once
#include <ATen/ATen.h>

namespace infini::ops::aten {
// FusedAddmm selects the frozen CPU/library algorithm. RetainProduct preserves
// the legacy Hygon temporary's lifetime through scaling; the typed route frees
// its temporary after copy_. Neither policy changes stream or qualification.
template <bool FusedAddmm, bool RetainProduct>
inline void gemm(at::Tensor &a, at::Tensor &b, at::Tensor &y,
                 bool transpose_a, bool transpose_b, float alpha, float beta) {
  if (transpose_a)
    a = a.transpose(-2, -1);
  if (transpose_b)
    b = b.transpose(-2, -1);
  if (alpha == 0.0F) {
    y.mul_(beta);
    return;
  }
  if constexpr (FusedAddmm) {
    if (a.dim() == 2)
      at::addmm_out(y, y, a, b, beta, alpha);
    else
      at::baddbmm_out(y, y, a, b, beta, alpha);
    return;
  }
  if constexpr (!RetainProduct) {
    if (beta == 0.0F) {
      y.copy_(at::matmul(a, b));
      y.mul_(alpha);
      return;
    }
  }
  auto product = at::matmul(a, b);
  if (beta == 0.0F) {
    y.copy_(product);
    y.mul_(alpha);
    return;
  }
  y.mul_(beta);
  y.add_(product, alpha);
}
} // namespace infini::ops::aten
