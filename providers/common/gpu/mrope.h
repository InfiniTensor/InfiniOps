#pragma once
#include "rotate.h"
#include <infini/ops/contracts/mrope.h>
namespace {
using MAttrs = contracts::Mrope::Attrs;
__global__ void rotate_axes(Floating x, Floating y, Floating cosines, Floating sines, Index ids, MAttrs v) {
  const Size half_dim = v.rotary_dim / 2;
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < x.count; i += gridDim.x * blockDim.x) {
    const Size lane = i % v.head_size;
    if (lane >= Size(v.rotary_dim)) {
      const auto bytes = x.storage == Floating::F64 ? 8 : x.storage == Floating::F32 ? 4 : 2;
      for (int b = 0; b < bytes; ++b)
        static_cast<char *>(y.ptr)[y.offset(i)*bytes+b] = static_cast<char *>(x.ptr)[x.offset(i)*bytes+b];
      continue;
    }
    if (lane >= half_dim) continue;
    Size axis = 0;
    if (ids.rank == 2) {
      if (v.interleaved) {
        if (lane % 3 == 1 && lane / 3 < v.sections_h) axis = 1;
        if (lane % 3 == 2 && lane / 3 < v.sections_w) axis = 2;
      } else {
        axis = lane < v.sections_t ? 0 : lane < v.sections_t + v.sections_h ? 1 : 2;
      }
    }
    const Size pos = ids.read(axis * x.sizes[0] + i / x.sizes[1]);
    const Size idx = (pos < cosines.sizes[0] ? pos : 0) * half_dim + lane;
    if (x.storage == Floating::F64)
      rotate_pair(x, y, i, i + half_dim, phase_value(cosines, idx), phase_value(sines, idx));
    else
      rotate_pair(x, y, i, i + half_dim, cosines.read(idx), sines.read(idx));
  }
}
struct Native final : Logical<contracts::Mrope> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto submit = [&](const Tensor &x, const Tensor &y) {
      if (!x.numel()) return;
      rotate_axes<<<blocks(x.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
          Floating(x), Floating(y), Floating(a.cos), Floating(a.sin), Index(a.p), v);
      check_launch();
    };
    submit(a.q, a.qo);
    submit(a.k, a.ko);
  }
};
} // namespace
