#include "../../marlin.h"

struct BangW4MarlinRepack {
  BangArray qweight, out, perm;
  int words, columns;
  bool gptq;
};
void launch_bang_w4_marlin_repack_strided(BangW4MarlinRepack, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangW4MarlinRepack a) {
  // Assign a whole packed word to one core. Invert the 16x64 tile map
  // so that no two threads write nibbles of the same word.
  for (int word = taskId; word < a.words; word += taskDim) {
    const int tile = word/128, lane = word % 128;
    const int base_k = (tile/(a.columns/64))*16 + ((lane/4)%4)*2;
    const int base_n = (tile%(a.columns/64))*64 + (lane%4)*16 + lane/16;
    unsigned packed = 0;
    for (int r = 0; r < 8; ++r) {
      int k = base_k + (r >> 2) + 8*(r&1);
      const int col = base_n + 8*((r/2)&1);
      if (a.perm.data) k = integer(a.perm, k);
      if (k < 0 || k >= a.out.shape[0]*16) continue;
      const int source = a.gptq ? ((k/8)*a.columns + col)*8 + k%8 : k*a.columns + layout::awq(col);
      packed |= nibble(a.qweight, source) << (r*4);
    }
    write_id(a.out, word, int(packed));
  }
}
} // namespace
void launch_bang_w4_marlin_repack_strided(BangW4MarlinRepack a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/w4_marlin_repack.h>
namespace {
struct Native final : Numeric<contracts::W4MarlinRepack> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU W4MarlinRepack exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.out.size(1) % 128 == 0;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_w4_marlin_repack_strided({
        array_of(a.qweight), array_of(a.out), array_of(a.perm),
        int(a.out.numel()), int(a.out.size(1)/2), bool(v.scheme)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
