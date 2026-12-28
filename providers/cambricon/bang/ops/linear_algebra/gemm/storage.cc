#include "../../real.h"
#include "../../matrix.h"

struct StorageGemm {
  BangArray left, right, out;
  int count, m, n, k;
  float alpha;
};
void launch_bang_gemm_storage(StorageGemm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageGemm a) {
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
void launch_bang_gemm_storage(StorageGemm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm.h>
namespace {
struct Native final : Numeric<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (auto status = domain(ctx, a, false); !status) return status;
    if (a.a.dtype() != DataType::kFloat64) return Support::No("domain.dtype: matrix a requires FP64");
    const auto reduction = a.a.size(v.trans_a.value_or(0) ? -2 : -1);
    if (reduction && a.y.numel() > (1u << 20) / reduction)
      return Support::No("domain.shape: output elements times reduction width exceeds 2^20");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.y.numel()) return;
    const int batches = int(a.y.ndim()) - int(a.a.ndim() > 1) - int(a.b.ndim() > 1);
    const auto left = matrix_view(a.a, a.y, batches, true, v.trans_a.value_or(0));
    const auto right = matrix_view(a.b, a.y, batches, false, v.trans_b.value_or(0));
    launch_bang_gemm_storage({
        left, right, array_of(a.y),
        int(a.y.numel()), left.shape[batches], right.shape[batches+1], left.shape[batches+1], v.alpha.value_or(1.f)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
