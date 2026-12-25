#include "../../real.h"

struct BangResizeBilinear2d {
  BangArray input, out;
  int count, h, w, oh, ow;
  float sy, sx;
  bool align;
};
void launch_bang_resize_bilinear2d_strided(BangResizeBilinear2d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ float coord(int i, float scale, bool align, int extent) {
  const float x = align ? i * scale : (i + 0.5f) * scale - 0.5f;
  return x <= 0 ? 0.f : x >= extent - 1 ? float(extent - 1) : x;
}
__mlu_func__ float sample(const BangArray &input, int i) {
  return input.type == kBangF64 ? bang_fp64::narrow(bang_fp64::read(input, i)) : load(input, i);
}
__mlu_global__ void compute(BangResizeBilinear2d a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int base = i / a.ow / a.oh * a.h * a.w;
    const float x = coord(i % a.ow, a.sx, a.align, a.w);
    const float y = coord(i / a.ow % a.oh, a.sy, a.align, a.h);
    const int x0 = int(x), y0 = int(y);
    const int x1 = x0 + 1 < a.w ? x0 + 1 : x0;
    const int y1 = y0 + 1 < a.h ? y0 + 1 : y0;
    const float fx = x - x0, fy = y - y0;
    const float lo = (1.f - fx) * sample(a.input, base + y0 * a.w + x0) +
                     fx * sample(a.input, base + y0 * a.w + x1);
    const float hi = (1.f - fx) * sample(a.input, base + y1 * a.w + x0) +
                     fx * sample(a.input, base + y1 * a.w + x1);
    const float value = (1.f - fy) * lo + fy * hi;
    if (a.out.type == kBangF64) bang_fp64::write(a.out, i, bang_fp64::widen(value));
    else store(a.out, i, value);
  }
}
} // namespace
void launch_bang_resize_bilinear2d_strided(BangResizeBilinear2d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/resize_bilinear2d.h>
namespace {
struct Native final : Numeric<contracts::ResizeBilinear2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto scale = [&](int axis, std::optional<double> factor) {
      const auto input = a.input.size(axis), output = a.out.size(axis);
      if (v.align_corners) return output == 1 ? 0.f : float(input - 1) / (output - 1);
      return factor ? float(1.0 / *factor) : float(input) / output;
    };
    launch_bang_resize_bilinear2d_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        int(a.input.size(-2)), int(a.input.size(-1)), int(a.out.size(-2)), int(a.out.size(-1)),
        scale(-2, v.scales_h), scale(-1, v.scales_w), v.align_corners},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
