#include "../../inference.h"

struct BangArgmax {
  BangArray input, out;
  int rows, extent, inner;
};
void launch_bang_argmax_strided(BangArgmax, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Compare IEEE-754 binary64 directly in two words. Conversion to FP32 would
// lose close ties and cannot distinguish large finite inputs from infinity.
__mlu_func__ bool larger64(const BangArray &x, int i, int best) {
  const auto *p = static_cast<const unsigned *>(x.data);
  const int a = 2*physical(x, i), b = 2*physical(x, best);
  const unsigned lo = p[a], hi = p[a+1], prev_lo = p[b], prev_hi = p[b+1];
  const unsigned u = hi & 0x7fffffffu, v = prev_hi & 0x7fffffffu;
  if (v > 0x7ff00000u || (v == 0x7ff00000u && prev_lo)) return false;
  if (u > 0x7ff00000u || (u == 0x7ff00000u && lo)) return true;
  if (!(u | v | lo | prev_lo)) return false;
  if ((hi ^ prev_hi) >> 31) return !(hi >> 31);
  if (hi >> 31) return u < v || (u == v && lo < prev_lo);
  return u > v || (u == v && lo > prev_lo);
}
__mlu_func__ bool larger(const BangArray &x, int i, int best) {
  if (x.type == kBangF64) return larger64(x, i, best);
  if (x.type == kBangI32) return integer(x, i) > integer(x, best);
  const float a = load(x, i), b = load(x, best);
  return b == b && (a != a || a > b);
}
__mlu_global__ void argmax(BangArgmax a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int start = (i/a.inner)*a.extent*a.inner + i%a.inner;
    int best = 0;
    for (int j = 1; j < a.extent; ++j)
      if (larger(a.input, start+j*a.inner, start+best*a.inner)) best = j;
    write_id(a.out, i, best);
  }
}
} // namespace
void launch_bang_argmax_strided(BangArgmax a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  argmax<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/argmax.h>
namespace {
struct Native final : Numeric<contracts::Argmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    int inner = 1, extent = int(a.input.numel());
    if (v.dim) {
      std::size_t axis = 0;
      if (!rules::reduction_detail::axis_index(a.input, *v.dim, axis))
        throw std::invalid_argument("invalid argmax axis");
      extent = int(a.input.size(axis));
      for (auto d = axis+1; d < a.input.ndim(); ++d) inner *= int(a.input.size(d));
    }
    launch_bang_argmax_strided({array_of(a.input), array_of(a.out), int(a.out.numel()), extent, inner},
                               static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
