#pragma once

#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <climits>
#include <cstdint>

extern "C" void launch_npu_gate(void *stream, void *g, void *u, void *d, void *y, void *du,
                               unsigned rows, unsigned width, unsigned gp, unsigned upitch, unsigned kind);

namespace infini::ops::aten_ops {
// The caller retains all tensors until the active NPU stream has completed.
// DataCopy uses whole 32-byte blocks and a fixed pitch per row.
inline bool npu_gate(bool sigmoid, const Tensor &gate, const Tensor &up, const Tensor &out,
                     const Tensor *dy = nullptr, const Tensor *dup = nullptr) {
  if (gate.size(-1) % 16 || gate.numel() < 4096 || gate.numel() > INT_MAX ||
      !out.IsContiguous() || (dy && (!dy->IsContiguous() || !dup->IsContiguous()))) return false;
  auto width = gate.size(-1);
  auto rows = gate.numel() / width;
  auto supported = [&](const Tensor &t) {
    auto pitch = t.stride(-2);
    return t.stride(-1) == 1 && pitch >= width && pitch <= INT_MAX / rows &&
           !(pitch % 16) && (pitch - width) / 16 <= UINT16_MAX &&
           (t.ndim() == 2 || t.stride(0) == t.size(1) * pitch);
  };
  if (!supported(gate) || !supported(up)) return false;
  auto address = [](const Tensor &x) { return const_cast<void *>(x.data()); };
  auto stream = c10_npu::getCurrentNPUStream().stream();
  launch_npu_gate(stream, address(gate), address(up), dy ? address(*dy) : nullptr,
                  address(out), dup ? address(*dup) : nullptr, rows, width,
                  gate.stride(-2), up.stride(-2), 2 * sigmoid + (dy != nullptr));
  return true;
}
} // namespace infini::ops::aten_ops
