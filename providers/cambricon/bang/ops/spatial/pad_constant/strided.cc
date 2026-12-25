#include "../../words.h"

struct BangPadConstant {
  BangArray input, out;
  int count, left[5];
  float value;
  bang_fp64::Bits wide;
};
void launch_bang_pad_constant_strided(BangPadConstant, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangPadConstant a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    int j = 0, q = i, step = 1;
    bool valid = true;
    for (int d = a.out.rank - 1; d >= 0; --d) {
      const int x = q % a.out.shape[d] - a.left[d];
      if (x < 0 || x >= a.input.shape[d]) { valid = false; break; }
      j += x * step;
      step *= a.input.shape[d];
      q /= a.out.shape[d];
    }
    if (a.out.type == kBangF64) {
      using namespace bang_fp64;
      write(a.out, i, valid ? read(a.input, j) : Word{a.wide.lo, a.wide.hi});
    } else store(a.out, i, valid ? load(a.input, j) : a.value);
  }
}
} // namespace
void launch_bang_pad_constant_strided(BangPadConstant a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/pad_constant.h>
namespace {
struct Native final : Numeric<contracts::PadConstant> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    int left[5]{};
    for (std::size_t i = 0; i < v.padding.size(); i += 2)
      left[a.out.ndim() - 1 - i / 2] = int(v.padding[i]);
    launch_bang_pad_constant_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        {left[0], left[1], left[2], left[3], left[4]}, float(v.value), bits_of(v.value)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
