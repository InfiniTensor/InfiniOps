#include "pitched.h"

struct BangCast {
  BangArray input, out;
  int count;
  bool pitched;
};
void launch_bang_cast_strided(BangCast, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCast a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i));
}
} // namespace
void launch_bang_cast_strided(BangCast a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.pitched) {
    expand_rows<<<grid, cnrtFuncTypeUnion1, queue>>>(
        static_cast<const unsigned short *>(a.input.data),
        static_cast<unsigned short *>(a.out.data), a.out.shape[0], a.out.shape[1], a.out.stride[0]);
  } else {
    compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
namespace {
struct Native final : Numeric<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() == a.out.dtype()) return Support::No("mixed floating cast only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    // Pitched outputs reach this domain only after the dense primary misses.
    // Re-evaluate the fast path on every binding; keep scalar coverage for
    // short rows, unusual addresses and devices outside the measured ISA.
    const bool pitched = a.out.numel() >= 2048 && pitched_widen(ctx, a);
    launch_bang_cast_strided({array_of(a.input), array_of(a.out), int(a.out.numel()), pitched},
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
