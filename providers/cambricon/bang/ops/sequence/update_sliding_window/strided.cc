#include "../../inference.h"

struct BangUpdateSlidingWindow {
  BangArray history, ids, init_indices, final_indices;
  int n, steps;
};
void launch_bang_update_sliding_window_strided(BangUpdateSlidingWindow, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangUpdateSlidingWindow a) {
  for (int b = taskId; b < a.n; b += taskDim) {
    const int from = read_index(a.init_indices, b, a.history.shape[0]);
    const int to = read_index(a.final_indices, b, a.history.shape[0]);
    if (from < 0 || to < 0) continue;
    const int w = a.history.shape[1];
    // Forward iteration is safe even when source and destination slots coincide.
    for (int j = 0; j < w; ++j) {
      const int s = j + a.steps;
      if (s < w) copy_id(a.history, to*w+j, a.history, from*w+s);
      else copy_id(a.history, to*w+j, a.ids, b*a.steps+s-w);
    }
  }
}
} // namespace
void launch_bang_update_sliding_window_strided(BangUpdateSlidingWindow a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/update_sliding_window.h>
namespace {
struct Native final : Numeric<contracts::UpdateSlidingWindow> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU UpdateSlidingWindow exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.sequence <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_update_sliding_window_strided({
        array_of(a.history), array_of(a.ids), array_of(a.init_indices),
        array_of(a.final_indices), int(a.init_indices.numel()), int(v.sequence)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
