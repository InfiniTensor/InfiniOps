#pragma once
#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <climits>

extern "C" void launch_npu_rotate(void *stream, unsigned char *x, unsigned char *cos,
    unsigned char *sin, unsigned char *out, unsigned tokens, unsigned heads,
    unsigned dim, unsigned width, unsigned reverse);

namespace infini::ops::aten_ops {
inline at::Tensor npu_rotate(const at::Tensor &x, const at::Tensor &cos,
                             const at::Tensor &sin, bool reverse) {
  const auto d = x.size(2), w = cos.size(2);
  if (d % 64 || w % 64 || w > 256 || d > 256 || x.size(1) > 4096 / d ||
      x.numel() > INT_MAX || !x.is_contiguous() || !cos.is_contiguous() ||
      !sin.is_contiguous()) return {};
  auto out = at::empty_like(x);
  auto ptr = [](const at::Tensor &t) { return static_cast<unsigned char *>(t.data_ptr()); };
  launch_npu_rotate(c10_npu::getCurrentNPUStream().stream(), ptr(x), ptr(cos),
                    ptr(sin), ptr(out), x.size(0), x.size(1), d, w, reverse);
  return out;
}
} // namespace infini::ops::aten_ops
