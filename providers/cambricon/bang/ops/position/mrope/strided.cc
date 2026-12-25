#include "../../inference.h"

struct BangMrope {
  BangArray q, k, cos, sin, p, qo, ko;
  int q_heads, heads, width, rot, t, h, w;
  bool interleaved;
};
void launch_bang_mrope_strided(BangMrope, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "../../binary64.h"
namespace {
__mlu_func__ bang_fp64::Word read_f64(const BangArray &a, int index) {
  const auto *p = static_cast<const unsigned *>(a.data) + 2*physical(a, index);
  return {p[0], p[1]};
}
__mlu_func__ void write_f64(const BangArray &a, int index, bang_fp64::Word x) {
  auto *p = static_cast<unsigned *>(a.data) + 2*physical(a, index);
  p[0] = x.lo;
  p[1] = x.hi;
}
__mlu_global__ void compute(BangMrope a) {
  for (int i = taskId; i < a.heads; i += taskDim) {
    const bool key = i >= a.q_heads;
    const auto &src = key ? a.k : a.q;
    const auto &dst = key ? a.ko : a.qo;
    const int start = (key ? i-a.q_heads : i)*a.width;
    const int row = start / src.shape[1];
    for (int j = 0; j < a.rot; ++j) {
      int axis = 0;
      if (a.p.rank == 2) {
        if (!a.interleaved) axis = j < a.t ? 0 : (j < a.t+a.h ? 1 : 2);
        else if (j%3 == 1 && j/3 < a.h) axis = 1;
        else if (j%3 == 2 && j/3 < a.w) axis = 2;
      }
      const int pos = read_index(a.p, axis*src.shape[0]+row, a.cos.shape[0]);
      const int idx = (pos < 0 ? 0 : pos)*a.rot + j;
      if (src.type == kBangF64) {
        using namespace bang_fp64;
        const auto s = read_f64(a.sin, idx), c = read_f64(a.cos, idx);
        const auto x = read_f64(src, start+j), y = read_f64(src, start+j+a.rot);
        auto neg = product(y, s);
        neg.hi ^= sign;
        write_f64(dst, start+j, sum(product(x, c), neg));
        write_f64(dst, start+j+a.rot, sum(product(y, c), product(x, s)));
        continue;
      }
      const float s = load(a.sin, idx), c = load(a.cos, idx);
      const float x = load(src, start+j), y = load(src, start+j+a.rot);
      store(dst, start+j, x*c - y*s);
      store(dst, start+j+a.rot, y*c + x*s);
    }
    for (int j = 2*a.rot; j < a.width; ++j) {
      if (src.type == kBangF64) write_f64(dst, start+j, read_f64(src, start+j));
      else store(dst, start+j, load(src, start+j));
    }
  }
}
} // namespace
void launch_bang_mrope_strided(BangMrope a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mrope.h>
namespace {
struct Native final : Numeric<contracts::Mrope> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_mrope_strided({
        array_of(a.q), array_of(a.k), array_of(a.cos),
        array_of(a.sin), array_of(a.p), array_of(a.qo),
        array_of(a.ko), int(a.q.numel()/v.head_size), int((a.q.numel()+a.k.numel())/v.head_size),
        v.head_size, v.rotary_dim/2, v.sections_t, v.sections_h, v.sections_w, v.interleaved},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
