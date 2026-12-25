#include "../../fp32.h"

struct BangGemm {
  BangView a, b, y;
  int m, n, k, count;
  float alpha;
};
void launch_bang_gemm(BangGemm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ int matrix_offset(const BangView &v, int batch, int row, int col) {
  const int base = v.rank == 3 && v.shape[0] > 1 ? batch * v.stride[0] : 0;
  return base + row * v.stride[v.rank - 2] + col * v.stride[v.rank - 1];
}
__mlu_global__ void small_gemm(BangGemm g) {
  for (int i = taskId; i < g.count; i += taskDim) {
    const int batch = i / g.n / g.m, row = i / g.n % g.m, col = i % g.n;
    const int left = matrix_offset(g.a, batch, row, 0);
    const int right = matrix_offset(g.b, batch, 0, col);
    float sum = 0;
    for (int j = 0; j < g.k; ++j)
      sum += g.a.data[left + j * g.a.stride[g.a.rank - 1]] *
             g.b.data[right + j * g.b.stride[g.b.rank - 2]];
    g.y.data[matrix_offset(g.y, batch, row, col)] = sum * g.alpha;
  }
}
} // namespace
void launch_bang_gemm(BangGemm g, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  small_gemm<<<grid, cnrtFuncTypeUnion1, queue>>>(g);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm.h>
namespace {
struct Native final : FloatKernel<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto k = a.a.size(v.trans_a.value_or(0) ? -2 : -1);
    if (a.y.ndim() > 3 || a.a.ndim() > 3 || a.b.ndim() > 3 || !k || a.y.numel() > (1u << 20) / k)
      return Support::No("BANG small matrix product only");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.y.numel()) return;
    auto left = view(a.a), right = view(a.b);
    if (v.trans_a.value_or(0)) std::swap(left.stride[left.rank-2], left.stride[left.rank-1]);
    if (v.trans_b.value_or(0)) std::swap(right.stride[right.rank-2], right.stride[right.rank-1]);
    launch_bang_gemm({left, right, view(a.y), int(a.y.size(-2)), int(a.y.size(-1)),
        int(a.a.size(v.trans_a.value_or(0) ? -2 : -1)), int(a.y.numel()), float(v.alpha.value_or(1.f))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
