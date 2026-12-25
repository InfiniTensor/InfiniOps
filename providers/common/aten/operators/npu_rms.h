#pragma once
#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_npu_rms(void *stream, void *x, void *skip, void *weight, void *y,
                               void *sum, void *r, unsigned rows, unsigned width,
                               float eps, unsigned flags);
namespace infini::ops::aten_ops {
inline bool npu_rms(const Tensor &x, const Tensor &w, const Tensor &y, const Tensor &r,
                    float eps, bool offset, const Tensor *skip = nullptr,
                    const Tensor *sum = nullptr) {
  if (x.ndim() != 2 || x.size(1) % 128 || x.size(1) > 5120 || x.size(0) > 512 ||
      !x.IsContiguous() || !w.IsContiguous() || !y.IsContiguous() || !r.IsContiguous() ||
      (skip && (!skip->IsContiguous() || !sum->IsContiguous()))) return false;
  auto address = [](const Tensor &t) { return const_cast<void *>(t.data()); };
  launch_npu_rms(c10_npu::getCurrentNPUStream().stream(), address(x),
                 skip ? address(*skip) : nullptr, address(w), address(y),
                 sum ? address(*sum) : nullptr, address(r), x.size(0), x.size(1),
                 eps, 2 * offset + (skip != nullptr));
  return true;
}
} // namespace infini::ops::aten_ops
