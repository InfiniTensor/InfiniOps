#include "../../inference.h"

struct BangMambaSelectiveScan {
  BangArray output, x, dt, b, c, a_log, d, gate, dt_bias, state;
  int lanes;
};
void launch_bang_mamba_selective_scan_strided(BangMambaSelectiveScan, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMambaSelectiveScan a) {
  for (int i = taskId; i < a.lanes; i += taskDim) {
    const int steps = a.x.shape[1], channels = a.x.shape[2], width = a.state.shape[2];
    const int batch = i / channels, c = i % channels;
    for (int t = 0; t < steps; ++t) {
      const int token = batch*steps+t, j = token*channels+c;
      const float z = load(a.dt, j) + load(a.dt_bias, c), x = load(a.x, j);
      const float dt = z > 20.f ? z : log1pf(expf(z));
      float sum = 0;
      for (int s = 0; s < width; ++s) {
        const int h = i*width+s;
        const float decay = expf(-expf(load(a.a_log, c*width+s))*dt);
        const float value = decay*load(a.state, h) + dt*load(a.b, token*width+s)*x;
        store(a.state, h, value);
        sum += value * load(a.c, token*width+s);
      }
      const float g = load(a.gate, j);
      store(a.output, j, (sum + load(a.d, c)*x)*g*logistic(g));
    }
  }
}
} // namespace
void launch_bang_mamba_selective_scan_strided(BangMambaSelectiveScan a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mamba_selective_scan.h>
namespace {
struct Native final : Numeric<contracts::MambaSelectiveScan> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MambaSelectiveScan exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.output.numel()) return;
    launch_bang_mamba_selective_scan_strided({
        array_of(a.output), array_of(a.x), array_of(a.dt),
        array_of(a.b), array_of(a.c), array_of(a.a_log),
        array_of(a.d), array_of(a.gate), array_of(a.dt_bias),
        array_of(a.state), int(a.x.size(0)*a.x.size(2))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
