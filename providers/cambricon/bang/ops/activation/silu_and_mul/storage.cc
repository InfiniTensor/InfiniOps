#include "../../activation64.h"

struct StorageSiluAndMul {
  BangArray input, out;
  int count, width;
};
void launch_bang_silu_and_mul_storage(StorageSiluAndMul, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageSiluAndMul a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const int j = i + i/a.width*a.width;
    const auto gate = read(a.input, j);
    write(a.out, i, product(product(gate, logistic(gate)), read(a.input, j+a.width)));
  }
}
} // namespace
void launch_bang_silu_and_mul_storage(StorageSiluAndMul a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/silu_and_mul.h>
namespace {
struct Native final : Numeric<contracts::SiluAndMul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU SiluAndMul exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_silu_and_mul_storage({
        array_of(a.input), array_of(a.out), int(a.out.numel()), int(a.out.size(-1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
