#include "../../marlin.h"

struct BangW4MarlinGemm {
  BangArray a, packed_weight, scales, out, zeros, g_idx, perm, bias;
  int count, group;
  float alpha;
};
void launch_bang_w4_marlin_gemm_strided(BangW4MarlinGemm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangW4MarlinGemm a) {
  const int depth = a.a.shape[1], width = a.out.shape[1];
  for (int i = taskId; i < a.count; i += taskDim) {
    const int col = i % width, row = i/width;
    float sum = 0;
    for (int k = 0; k < depth; ++k) {
      const int source = a.perm.data ? integer(a.perm, k) : k;
      const int group = a.g_idx.data ? integer(a.g_idx, k) : k/a.group;
      if (source < 0 || source >= depth || group < 0 || group >= a.scales.shape[0]) continue;
      const int start = group*width;
      const int zero = a.zeros.data ? int(nibble(a.zeros, start+layout::zero(col))) : 8;
      const int quantized = int(nibble(a.packed_weight, layout::weight(k, col, width))) - zero;
      const float scale = load(a.scales, start+layout::scale(col, a.group >= depth));
      sum += load(a.a, row*depth+source) * (scale*quantized);
    }
    const float bias = a.bias.data ? load(a.bias, col) : 0.f;
    store(a.out, i, round_storage(sum, a.out.type)*a.alpha+bias);
  }
}
} // namespace
void launch_bang_w4_marlin_gemm_strided(BangW4MarlinGemm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/w4_marlin_gemm.h>
namespace {
struct Native final : Numeric<contracts::W4MarlinGemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU W4MarlinGemm exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.out.size(1)%64 == 0 && v.group_size <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_w4_marlin_gemm_strided({
        array_of(a.a), array_of(a.packed_weight), array_of(a.scales),
        array_of(a.out), array_of(a.zeros), array_of(a.g_idx),
        array_of(a.perm), array_of(a.bias), int(a.out.numel()), int(v.group_size < 0 ? a.a.size(1) : v.group_size), v.alpha},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
