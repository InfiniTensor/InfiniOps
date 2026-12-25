#include "../../numeric.h"

struct BangPerChannelQuantI8 {
  BangArray x, packed, scale;
  int rows, width;
};
void launch_bang_per_channel_quant_i8_strided(BangPerChannelQuantI8, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangPerChannelQuantI8 a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    float peak = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float x = fabsf(load(a.x, r * a.width + j));
      if (x > peak) peak = x;
    }
    const float scale = peak / 127.f < 1.e-8f ? 1.e-8f : peak / 127.f;
    store(a.scale, r, scale);
    const float inv = 1.f / scale;
    for (int j = 0; j < a.width; ++j) {
      const int i = r * a.width + j;
      const float x = load(a.x, i) * inv;
      const int code = x >= 127.f ? 127 : x <= -127.f ? -127 : int(roundf(x));
      static_cast<signed char *>(a.packed.data)[physical(a.packed, i)] = static_cast<signed char>(code);
    }
  }
}
} // namespace
void launch_bang_per_channel_quant_i8_strided(BangPerChannelQuantI8 a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/per_channel_quant_i8.h>
namespace {
struct Native final : Numeric<contracts::PerChannelQuantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.x.numel()) return;
    launch_bang_per_channel_quant_i8_strided({array_of(a.x), array_of(a.packed), array_of(a.scale),
        int(a.x.size(0)), int(a.x.size(-1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
