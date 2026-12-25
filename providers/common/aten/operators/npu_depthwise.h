#pragma once

#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_npu_depthwise(void *, unsigned char *, unsigned char *,
    unsigned char *, unsigned char *, unsigned char *, unsigned, unsigned);

namespace infini::ops::aten_ops {
template<bool Reverse, typename A>
bool npu_depthwise(const A &a) {
  const auto rows = a.x.size(1), channels = a.x.size(2);
  if (a.x.size(0) != 1 || rows > 160 || channels % 32 || channels > 65536 ||
      !a.w.IsContiguous()) return false;
  if constexpr (Reverse) {
    if (!a.dy.IsContiguous() || !a.dx.IsContiguous()) return false;
  } else if (!a.y.IsContiguous()) return false;
  auto x = view(a.x).contiguous();
  auto taps = view(a.w).squeeze(1).t().contiguous();
  auto ptr = [](const at::Tensor &v) { return static_cast<unsigned char *>(v.data_ptr()); };
  auto stream = c10_npu::getCurrentNPUStream().stream();
  if constexpr (Reverse) {
    auto dw = a.dw ? at::empty_like(taps) : at::Tensor();
    launch_npu_depthwise(stream, ptr(x), ptr(taps), ptr(view(a.dy)), ptr(view(a.dx)),
                         a.dw ? ptr(dw) : nullptr, rows, channels);
    if (a.dw) view(*a.dw).squeeze(1).copy_(dw.t());
  } else {
    launch_npu_depthwise(stream, ptr(x), ptr(taps), nullptr, ptr(view(a.y)), nullptr, rows, channels);
  }
  return true;
}
} // namespace infini::ops::aten_ops
