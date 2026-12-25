#include "../../words.h"

struct StorageMul {
  BangArray input, other, out;
  int count;
};
void launch_bang_mul_storage(StorageMul, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageMul a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const auto x = read(a.input, i), y = read(a.other, i);
    write(a.out, i, a.out.type == kBangF64 ? product(x, y) : mul_bits(x, y));
  }
}
} // namespace
void launch_bang_mul_storage(StorageMul a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mul.h>
namespace {
struct Native final : Numeric<contracts::Mul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Mul exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && !floating(a.input);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_mul_storage({
        array_of(a.input, &a.out), array_of(a.other, &a.out), array_of(a.out),
        int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
