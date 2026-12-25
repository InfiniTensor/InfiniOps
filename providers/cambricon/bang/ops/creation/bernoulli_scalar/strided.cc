#include "../../counter.h"

struct BangBernoulliScalar {
  BangArray out;
  int count;
  BangCounter rng;
  float probability;
};
void launch_bang_bernoulli_scalar_strided(BangBernoulliScalar, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangBernoulliScalar a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, float(sample(a.rng, i) < a.probability));
}
} // namespace
void launch_bang_bernoulli_scalar_strided(BangBernoulliScalar a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/bernoulli_scalar.h>
namespace {
struct Native final : Numeric<contracts::BernoulliScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU BernoulliScalar exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_bernoulli_scalar_strided({
        array_of(a.out), int(a.out.numel()), counter(a.seed, a.offset), float(v.probability)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
