#include "../../words.h"

struct BangSeparateTableRope {
  BangArray input, positions, sine, cosine, out;
  int pairs, heads, width, positions_count, table_size;
  bool neox;
};
void launch_bang_separate_table_rope_strided(BangSeparateTableRope, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "../../../common/rope.mlu.h"
namespace {
__mlu_global__ void rotate_tokens(BangSeparateTableRope a) {
  if (__is_mpu()) return;
  __nram__ RopeTile tile;
  const int pairs = a.width / 2;
  const int tokens = a.pairs / pairs / a.heads;
  const bool fp32 = a.sine.type == kBangF32;
  const int size = fp32 ? 4 : 2;
  for (int token = taskId; token < tokens; token += taskDim) {
    const int pos = read_index(a.positions, token % a.positions_count, a.table_size);
    if (pos < 0) continue;
    const auto row = static_cast<long long>(pos) * size;
    tile.phase(tile.cosine, static_cast<const char *>(a.cosine.data) + row * a.cosine.stride[0],
               pairs, fp32);
    tile.phase(tile.sine, static_cast<const char *>(a.sine.data) + row * a.sine.stride[0],
               pairs, fp32);
    const int base = token * a.heads * a.width;
    tile.rotate<true>(static_cast<const RopeTile::Word *>(a.input.data) + physical(a.input, base),
                      static_cast<RopeTile::Word *>(a.out.data) + physical(a.out, base),
                      a.heads, pairs, a.input.stride[a.input.rank - 2], a.out.stride[a.out.rank - 2]);
  }
}

bool vector_view(const BangArray &v, int width) {
  const int stride = v.stride[v.rank - 2];
  return v.stride[v.rank - 1] == 1 && stride >= width && stride % 64 == 0 &&
         stride <= INT32_MAX / 2;
}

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
  if (a.neox && a.input.type == kBangBF16 && a.positions.type == kBangI64 &&
      (a.sine.type == kBangBF16 || a.sine.type == kBangF32) &&
      (a.width == 128 || a.width == 256) && a.heads >= 2 && a.heads <= 32 &&
      a.sine.stride[1] == 1 && a.cosine.stride[1] == 1 &&
      vector_view(a.input, a.width) && vector_view(a.out, a.width))
    rotate_tokens<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  else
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
