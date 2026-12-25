#include "../../words.h"

struct StorageCast {
  BangArray input, out;
  int count;
};
void launch_bang_cast_storage(StorageCast, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageCast a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.input, i);
    write(a.out, i, a.out.type == kBangBYTE ? Word{unsigned(x != 0), 0} : truncate_float(x));
  }
}
} // namespace
void launch_bang_cast_storage(StorageCast a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
namespace {
struct Native final : Numeric<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Cast exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && floating(a.input) && !floating(a.out) && a.out.dtype() != DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_cast_storage({
        array_of(a.input), array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
