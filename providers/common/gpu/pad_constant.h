#pragma once
#include "bitwise.h"
#include "floating.h"
#include <infini/ops/contracts/pad_constant.h>

namespace {
struct Padding { Size before[5]{}; };
__global__ void compute(View x, Floating out, Padding pad, Size bytes, double value, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    Size index = i, src = 0, step = 1;
    bool inside = true;
    for (Size d = out.rank; d-- > 0;) {
      const Size pos = index % out.sizes[d];
      index /= out.sizes[d];
      if (pos < pad.before[d] || pos - pad.before[d] >= x.sizes[d]) {
        inside = false;
        break;
      }
      src += (pos - pad.before[d]) * step;
      step *= x.sizes[d];
    }
    if (inside) copy_bits(x, src, out, i, bytes);
    else if (out.storage == Floating::F64) out.at<double>(i) = value;
    else out.write(i, float(value));
  }
}

struct Native final : BitwiseKernel<contracts::PadConstant> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    Padding pad;
    for (Size j = 0; j < v.padding.size() / 2; ++j)
      pad.before[a.out.ndim() - 1 - j] = v.padding[2 * j];
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), Floating(a.out), pad, a.out.element_size(), v.value, n);
    check_launch();
  }
};
} // namespace
