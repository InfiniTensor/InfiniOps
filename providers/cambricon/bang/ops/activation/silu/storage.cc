#include "../../activation64.h"

struct StorageSilu {
  BangArray input, out;
  int count;
};
void launch_bang_silu_storage(StorageSilu, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageSilu a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const auto x = read(a.input, i);
    write(a.out, i, product(x, logistic(x)));
  }
}
} // namespace
void launch_bang_silu_storage(StorageSilu a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/silu.h>
namespace {
struct Native final : Numeric<contracts::Silu> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Silu exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_silu_storage({
        array_of(a.input), array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
