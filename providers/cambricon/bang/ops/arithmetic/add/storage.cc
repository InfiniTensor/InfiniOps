#include "../../words.h"

struct StorageAdd {
  BangArray input, other, out;
  int count;
  bang_fp64::Bits alpha;
};
void launch_bang_add_storage(StorageAdd, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageAdd a) {
  using namespace bang_fp64;
  const Word alpha{a.alpha.lo, a.alpha.hi};
  for (int i = taskId; i < a.count; i += taskDim) {
    const auto x = read(a.input, i), y = read(a.other, i);
    write(a.out, i, a.out.type == kBangF64 ? sum(x, product(y, alpha)) : add_bits(x, mul_bits(y, alpha)));
  }
}
} // namespace
void launch_bang_add_storage(StorageAdd a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/add.h>
namespace {
struct Native final : Numeric<contracts::Add> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Add exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && !floating(a.input);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_add_storage({
        array_of(a.input, &a.out), array_of(a.other, &a.out), array_of(a.out),
        int(a.out.numel()), a.out.dtype() == DataType::kFloat64
            ? bits_of(v.alpha) : bits_of(std::int64_t(v.alpha))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
