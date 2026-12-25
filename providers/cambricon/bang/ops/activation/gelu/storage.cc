#include "../../activation64.h"

struct StorageGelu {
  BangArray input, out;
  int count;
  bool approximate;
};
void launch_bang_gelu_storage(StorageGelu, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageGelu a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const auto x = read(a.input, i);
    write(a.out, i, gelu(x, a.approximate));
  }
}
} // namespace
void launch_bang_gelu_storage(StorageGelu a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gelu.h>
namespace {
struct Native final : Numeric<contracts::Gelu> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Gelu exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_gelu_storage({
        array_of(a.input), array_of(a.out), int(a.out.numel()), v.tanh_approximation},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
