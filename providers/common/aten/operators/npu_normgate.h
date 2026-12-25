#pragma once
#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <climits>

extern "C" void launch_npu_norm_gate(void *stream, unsigned char *x, unsigned char *w,
    unsigned char *z, unsigned char *r, unsigned char *y, unsigned char *dy, unsigned char *dz,
    unsigned char *partial, unsigned rows, float eps, unsigned flags);

namespace infini::ops::aten_ops {
inline bool npu_norm_gate(const Tensor &x, const Tensor &w, const Tensor &z,
                          const Tensor &r, const Tensor &y, float eps,
                          const Tensor *dy = nullptr, const Tensor *dz = nullptr,
                          const Tensor *dw = nullptr) {
  if (x.size(1) != 128 || x.size(0) % 16 || x.numel() > INT_MAX || !x.IsContiguous() ||
      !w.IsContiguous() || !z.IsContiguous() || !y.IsContiguous() || !r.IsContiguous() ||
      (dy && (!dy->IsContiguous() || !dz->IsContiguous()))) return false;
  auto ptr = [](const Tensor &t) {
    return static_cast<unsigned char *>(const_cast<void *>(t.data()));
  };
  auto partial = dw ? at::empty({int64_t(x.size(0)/16), 128}, view(r).options()) : at::Tensor();
  launch_npu_norm_gate(c10_npu::getCurrentNPUStream().stream(), ptr(x), ptr(w), ptr(z), ptr(r),
        ptr(y), dy ? ptr(*dy) : nullptr, dz ? ptr(*dz) : nullptr,
        dw ? static_cast<unsigned char *>(partial.data_ptr()) : nullptr, x.size(0), eps,
        dw ? 2 : unsigned(dy != nullptr));
  if (dw) view(*dw).copy_(partial.sum(0));
  return true;
}
} // namespace infini::ops::aten_ops
