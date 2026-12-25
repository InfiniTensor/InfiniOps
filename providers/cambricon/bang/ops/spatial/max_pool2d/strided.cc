#include "../../real.h"

struct BangMaxPool2d {
  BangArray input, out, indices;
  int count, h, w, oh, ow, kh, kw, sh, sw, ph, pw;
  int dh, dw;
};
void launch_bang_max_pool2d_strided(BangMaxPool2d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMaxPool2d a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int row = (i / a.ow % a.oh) * a.sh - a.ph;
    const int col = (i % a.ow) * a.sw - a.pw;
    const int base = i / (a.oh * a.ow) * a.h * a.w;
    float best = -INFINITY;
    bang_fp64::Word wide{0, 0xfff00000u};
    int index = -1;
    for (int r = 0; r < a.kh; ++r) {
      const int y = row + r * a.dh;
      for (int c = 0; c < a.kw; ++c) {
        const int x = col + c * a.dw;
        if (y < 0 || x < 0 || y >= a.h || x >= a.w) continue;
        if (a.input.type == kBangF64) {
          using namespace bang_fp64;
          const auto value = read(a.input, base + y * a.w + x);
          if (index < 0 || greater(value, wide) || nan_bits(value)) {
            wide = value;
            index = y * a.w + x;
          }
          continue;
        }
        const float value = load(a.input, base + y * a.w + x);
        if (index < 0 || value > best || value != value) {
          best = value;
          index = y * a.w + x;
        }
      }
    }
    if (a.out.type == kBangF64) bang_fp64::write(a.out, i, wide);
    else store(a.out, i, best);
    if (a.indices.data) {
      auto *words = static_cast<int *>(a.indices.data) + 2 * physical(a.indices, i);
      words[0] = index;
      words[1] = index < 0 ? -1 : 0;
    }
  }
}
} // namespace
void launch_bang_max_pool2d_strided(BangMaxPool2d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/max_pool2d.h>
namespace {
struct Native final : Numeric<contracts::MaxPool2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.dtype() == DataType::kFloat32 || !a.out.numel() ||
        a.out.numel() > (1u << 23) / v.kernel[0] / v.kernel[1])
      return Support::No("bounded non-FP32 pooling only");
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    for (int j = 0; j < 2; ++j)
      if (std::int64_t(a.out.size(j - 2)) * stride[j] + v.kernel[j] * v.dilation[j] > INT32_MAX)
        return Support::No("pooling window exceeds int32 coordinates");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    launch_bang_max_pool2d_strided({array_of(a.input), array_of(a.out), array_of(a.indices), int(a.out.numel()),
        int(a.input.size(-2)), int(a.input.size(-1)), int(a.out.size(-2)), int(a.out.size(-1)),
        int(v.kernel[0]), int(v.kernel[1]), int(stride[0]), int(stride[1]),
        int(v.padding[0]), int(v.padding[1]), int(v.dilation[0]), int(v.dilation[1])},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
