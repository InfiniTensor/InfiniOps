#include "../../words.h"

struct BangSeparateTableRope {
  BangArray input, positions, sine, cosine, out;
  int pairs, heads, width, positions_count, table_size;
  bool neox;
};
void launch_bang_separate_table_rope_strided(BangSeparateTableRope, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangSeparateTableRope a) {
  for (int i = taskId; i < a.pairs; i += taskDim) {
    const int d = i % (a.width / 2);
    const int head = i / (a.width / 2);
    const int token = (head / a.heads) % a.positions_count;
    const int pos = read_index(a.positions, token, a.table_size);
    if (pos < 0) continue;
    const int index = pos * (a.width / 2) + d;
    const int p = head * a.width + (a.neox ? d : 2 * d);
    const int q = p + (a.neox ? a.width / 2 : 1);
    if (a.input.type == kBangF64) {
      using namespace bang_fp64;
      const auto c = read(a.cosine, index), s = read(a.sine, index);
      const auto x = read(a.input, p), y = read(a.input, q);
      auto neg = product(y, s);
      neg.hi ^= sign;
      write(a.out, p, sum(product(x, c), neg));
      write(a.out, q, sum(product(x, s), product(y, c)));
      continue;
    }
    const float c = load(a.cosine, index), s = load(a.sine, index);
    const float x = load(a.input, p), y = load(a.input, q);
    store(a.out, p, x * c - y * s);
    store(a.out, q, x * s + y * c);
  }
}
} // namespace
void launch_bang_separate_table_rope_strided(BangSeparateTableRope a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/separate_table_rope.h>
namespace {
struct Native final : Numeric<contracts::SeparateTableRope> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if ((a.input.dtype() == DataType::kFloat64) != (a.sin_table.dtype() == DataType::kFloat64))
      return Support::No("binary64 rotation requires matching precision tables");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_separate_table_rope_strided({array_of(a.input), array_of(a.positions), array_of(a.sin_table),
        array_of(a.cos_table), array_of(a.out), int(a.out.numel() / 2),
        int(a.input.size(-2)), int(a.input.size(-1)), int(a.positions.numel()),
        int(a.sin_table.size(0)), v.is_neox},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
