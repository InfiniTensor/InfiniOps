#include "../../numeric.h"

struct BangRmsNormGateMul {
  BangArray input, weight, gate, out;
  int rows, width;
  float eps;
  bool sigmoid;
};
void launch_bang_rms_norm_gate_mul_strided(BangRmsNormGateMul, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangRmsNormGateMul a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int base = r * a.width;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float x = load(a.input, base + j);
      sum += x * x;
    }
    const float inv = 1.f / sqrtf(sum / a.width + a.eps);
    for (int j = 0; j < a.width; ++j) {
      const float x = load(a.input, base + j);
      const float g = load(a.gate, base + j);
      const float norm = round_storage(x * inv * load(a.weight, j), a.input.type);
      const float gate = (a.sigmoid ? 1.f : g) / (1.f + expf(-g));
      store(a.out, base + j, norm * round_storage(gate, a.gate.type));
    }
  }
}
} // namespace
void launch_bang_rms_norm_gate_mul_strided(BangRmsNormGateMul a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/rms_norm_gate_mul.h>
namespace {
struct Native final : Numeric<contracts::RmsNormGateMul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_rms_norm_gate_mul_strided({array_of(a.input), array_of(a.weight), array_of(a.gate), array_of(a.out),
        int(a.input.size(0)), int(a.input.size(1)), v.eps, v.sigmoid_gate},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
