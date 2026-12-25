#include "../../real.h"
#include "../../matrix.h"

struct StorageMatmul {
  BangArray left, right, out;
  int count, m, n, k;
  float alpha;
};
void launch_bang_matmul_storage(StorageMatmul, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageMatmul a) {
  using namespace bang_fp64;
  const auto alpha = widen(a.alpha);
  for (int i = taskId; i < a.count; i += taskDim) {
    const int l = i / a.n * a.k;
    const int r = i / a.n / a.m * a.n * a.k + i % a.n;
    Word dot{};
    for (int j = 0; j < a.k; ++j)
      dot = sum(dot, product(read(a.left, l+j), read(a.right, r+j*a.n)));
    write(a.out, i, product(alpha, dot));
  }
}
} // namespace
void launch_bang_matmul_storage(StorageMatmul a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/matmul.h>
namespace {
struct Native final : Numeric<contracts::Matmul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Matmul exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64 &&
           (!a.input.size(-1) ||
            a.out.numel() <= (1u << 20) / a.input.size(-1));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const int batches = int(a.out.ndim()) - int(a.input.ndim() > 1) - int(a.other.ndim() > 1);
    const auto left = matrix_view(a.input, a.out, batches, true, false);
    const auto right = matrix_view(a.other, a.out, batches, false, false);
    launch_bang_matmul_storage({
        left, right, array_of(a.out),
        int(a.out.numel()), left.shape[batches], right.shape[batches+1], left.shape[batches+1], 1.f},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
