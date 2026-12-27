#include "pitched.h"

void launch_bang_cast_pitched(const void *, void *, int, int, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_cast_pitched(const void *x, void *y, int rows, int width, int pitch,
                              cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  expand_rows<false><<<grid, cnrtFuncTypeUnion1, queue>>>(
      static_cast<const unsigned short *>(x), static_cast<unsigned short *>(y), rows, width, width, pitch, 1);
  check_bang_launch();
}
#else
#include <infini/ops/online.h>
namespace {
struct Pitched final : Numeric<contracts::Cast>, sdk::source::BindingLimited {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!domain(ctx, a) || !pitched_widen(ctx, a))
      return Support::No("requires dense BF16 to pitched FP32 rows on MTP592");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_cast_pitched(a.input.data(), output_of(a.out), int(a.out.size(0)),
                             int(a.out.size(1)), int(a.out.stride(0)),
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, Pitched)
