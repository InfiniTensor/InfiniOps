#pragma once

#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <climits>

extern "C" void launch_npu_ce(void *stream, unsigned char *x, unsigned char *ids,
                             unsigned char *mx, unsigned char *inv, unsigned char *loss,
                             unsigned char *scratch_or_grad, unsigned rows, unsigned cols,
                             unsigned pitch, unsigned start, unsigned vocab, unsigned mode);

namespace infini::ops::aten_ops {
inline bool npu_entropy_layout(int64_t rows, int64_t cols, int64_t pitch) {
  return rows > 0 && cols >= 4096 && cols <= 128 * 4096 && pitch >= cols && pitch <= INT_MAX / rows;
}

// The operator contract already checked types and disjointness. Submit dense
// views directly instead of constructing several external ATen tensor wrappers.
template<bool Reverse, class A>
bool npu_vocab(const A &a) {
  const auto &z = a.logits;
  const int64_t rows = z.size(0), cols = z.size(1), pitch = z.stride(0);
  if ((z.dtype() != DataType::kFloat32 && z.dtype() != DataType::kBFloat16) ||
      !npu_entropy_layout(rows, cols, pitch) || z.stride(1) != 1 ||
      !a.targets.IsContiguous() || !a.row_max.IsContiguous() || !a.inverse_sum.IsContiguous())
    return false;
  auto ptr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
  at::Tensor scratch;
  unsigned char *dest, *loss;
  if constexpr (Reverse) {
    if (!a.grad_logits.IsContiguous() || !a.grad_loss.IsContiguous()) return false;
    dest = ptr(a.grad_logits);
    loss = ptr(a.grad_loss);
  } else {
    if (!a.loss.IsContiguous()) return false;
    auto opts = at::TensorOptions().device(at::kPrivateUse1, z.device().index()).dtype(at::kFloat);
    scratch = at::empty({rows, (cols + 4095) / 4096, 8}, opts);
    dest = static_cast<unsigned char *>(scratch.data_ptr());
    loss = ptr(a.loss);
  }
  launch_npu_ce(c10_npu::getCurrentNPUStream().stream(), ptr(z), ptr(a.targets), ptr(a.row_max),
                ptr(a.inverse_sum), loss, dest, rows, cols, pitch, 0, cols,
                int(z.dtype() == DataType::kBFloat16) + 2 * int(Reverse));
  return true;
}

inline bool npu_entropy(const at::Tensor &z, const at::Tensor &ids, const at::Tensor &maximum,
                        const at::Tensor &inverse, const at::Tensor &loss,
                        const at::Tensor &out = {}, int64_t start = 0, int64_t vocab = 0) {
  const bool reverse = out.defined();
  const int64_t rows = z.size(0), cols = z.size(1), pitch = z.stride(0);
  const bool bf16 = z.scalar_type() == at::kBFloat16;
  if ((!bf16 && z.scalar_type() != at::kFloat) || !npu_entropy_layout(rows, cols, pitch) ||
      z.stride(1) != 1 ||
      (reverse && (!out.is_contiguous() || out.data_ptr() == z.data_ptr() || out.scalar_type() != z.scalar_type() ||
                   vocab > INT_MAX || start < 0 || start > vocab - cols)) ||
      !ids.is_contiguous() || !maximum.is_contiguous() || !inverse.is_contiguous() ||
      !loss.is_contiguous()) return false;
  // Forward uses one 32-byte partial-reduction record per tile.
  auto dst = reverse ? out : at::empty({rows, (cols + 4095) / 4096, 8}, maximum.options());
  auto ptr = [](const at::Tensor &x) { return static_cast<unsigned char *>(x.data_ptr()); };
  launch_npu_ce(c10_npu::getCurrentNPUStream().stream(), ptr(z), ptr(ids), ptr(maximum),
                ptr(inverse), ptr(loss), ptr(dst), rows, cols, pitch, start, reverse ? vocab : cols,
                int(bf16) + 2 * int(reverse));
  return true;
}
} // namespace infini::ops::aten_ops
