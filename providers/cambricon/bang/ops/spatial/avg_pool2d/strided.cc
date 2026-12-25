#include "../../real.h"

struct BangAvgPool2d {
  BangArray input, out;
  int count, h, w, oh, ow, kh, kw, sh, sw, ph, pw;
  bool include_pad;
  float divisor;
  bang_fp64::Bits wide_divisor;
};
void launch_bang_avg_pool2d_strided(BangAvgPool2d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangAvgPool2d a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int row = (i / a.ow % a.oh) * a.sh - a.ph;
    const int col = (i % a.ow) * a.sw - a.pw;
    const int base = i / (a.oh * a.ow) * a.h * a.w;
    int count = 0;
    float sum = 0.f;
    bang_fp64::Word wide{};
    for (int y = row; y < row + a.kh && y < a.h + a.ph; ++y) {
      for (int x = col; x < col + a.kw && x < a.w + a.pw; ++x) {
        const bool valid = y >= 0 && x >= 0 && y < a.h && x < a.w;
        if (valid && a.input.type == kBangF64)
          wide = bang_fp64::sum(wide, bang_fp64::read(a.input, base + y * a.w + x));
        else if (valid) sum += load(a.input, base + y * a.w + x);
        if (valid || a.include_pad) ++count;
      }
    }
    if (a.out.type == kBangF64) {
      using namespace bang_fp64;
      write(a.out, i, divide(wide, a.divisor ? scalar(a.wide_divisor) : widen(float(count))));
    } else store(a.out, i, sum / (a.divisor ? a.divisor : float(count)));
  }
}
} // namespace
void launch_bang_avg_pool2d_strided(BangAvgPool2d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/avg_pool2d.h>
namespace {
struct Native final : Numeric<contracts::AvgPool2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.dtype() == DataType::kFloat32 || !a.out.numel() ||
        a.out.numel() > (1u << 23) / v.kernel[0] / v.kernel[1])
      return Support::No("bounded non-FP32 pooling only");
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    for (int j = 0; j < 2; ++j)
      if (std::int64_t(a.out.size(j - 2)) * stride[j] + v.kernel[j] > INT32_MAX)
        return Support::No("pooling window exceeds int32 coordinates");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    launch_bang_avg_pool2d_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        int(a.input.size(-2)), int(a.input.size(-1)), int(a.out.size(-2)), int(a.out.size(-1)),
        int(v.kernel[0]), int(v.kernel[1]), int(stride[0]), int(stride[1]),
        int(v.padding[0]), int(v.padding[1]), v.count_include_pad, float(v.divisor_override.value_or(0)),
        bits_of(double(v.divisor_override.value_or(0)))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
