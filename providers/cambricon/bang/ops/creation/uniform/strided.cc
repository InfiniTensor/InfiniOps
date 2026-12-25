#include "../../counter.h"

struct BangUniform {
  BangArray out;
  int count;
  BangCounter rng;
  float base, span;
};
void launch_bang_uniform_strided(BangUniform, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangUniform a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, a.base + a.span * sample(a.rng, i));
}
} // namespace
void launch_bang_uniform_strided(BangUniform a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/uniform.h>
namespace {
struct Native final : Numeric<contracts::Uniform> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Uniform exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_uniform_strided({
        array_of(a.out), int(a.out.numel()), counter(a.seed, a.offset), float(v.from), float(v.to-v.from)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
