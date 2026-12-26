#include "../../matrix.h"

void launch_bang_gemm_reduced(BangProduct, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "../bf16_short_bmm.h"
namespace {
constexpr int projection_rows = 32;

// All three depths are multiples of 512. Only the row tile can be partial.
// One task computes a column for up to 32 rows. Vectorize across rows
// only, keeping the scalar kernel's FP32 reduction order and BF16 pack.
__mlu_global__ void project_eight(BangProduct a) {
  using Word = unsigned short;
  constexpr int lanes = projection_rows, block = 512;
  __nram__ Word tile[lanes * block], weight[8 * block], output[lanes];
  __nram__ float rows[lanes * block], columns[lanes * block], product[lanes], sum[lanes];
  const int row = taskId / 8 * lanes, col = taskId % 8;
  const int count = a.rows - row < lanes ? a.rows - row : lanes;
  const auto *x = static_cast<const Word *>(a.left.data) + row * a.depth;
  const auto *b = static_cast<const Word *>(a.right.data);
  auto *y = static_cast<Word *>(a.out.data) + row * 8 + col;
  const int stride = a.right.stride[0];
  if (count < lanes) __bang_write_value(tile, lanes * block, Word(0));
  __bang_write_value(sum, lanes, 0.f);
  for (int k = 0; k < a.depth; k += block) {
    __memcpy(tile, x + k, block * sizeof(Word), GDRAM2NRAM,
             block * sizeof(Word), a.depth * sizeof(Word), count - 1);
    if (stride == 1)
      __memcpy(weight, b + col * a.depth + k, block * sizeof(Word), GDRAM2NRAM);
    else
      __memcpy(weight, b + k * 8, block * 8 * sizeof(Word), GDRAM2NRAM);
    __bang_bfloat162float(rows, reinterpret_cast<bfloat16_t *>(tile), lanes * block);
    __bang_transpose(columns, rows, lanes, block);
    const Word *w = weight + (stride == 1 ? 0 : col);
    for (int j = 0; j < block; ++j) {
      __bang_mul_scalar(product, columns + j * lanes, unpack_bf16(w[j * stride]), lanes);
      __bang_add(sum, sum, product, lanes);
    }
  }
  for (int i = 0; i < count; ++i) output[i] = pack_bf16(sum[i]);
  __memcpy(y, output, sizeof(Word), NRAM2GDRAM, 8 * sizeof(Word), sizeof(Word), count - 1);
}

} // namespace
void launch_bang_gemm_reduced(BangProduct a, cnrtQueue_t queue) {
  if (launch_short_bmm(a, queue)) return;
  const cnrtDim3_t grid = {4, 8, 1};
  const auto dense = [](const BangArray &x) {
    return x.type == kBangBF16 && x.rank == 2 &&
           ((x.stride[1] == 1 && x.stride[0] == x.shape[1]) ||
            (x.stride[0] == 1 && x.stride[1] == x.shape[0]));
  };
  // matrix_view normalizes transpose flags. The existing 2^22 work
  // limit caps these projections at 204, 102 and 30 rows respectively.
  if (a.cols == 8 && (a.depth == 2560 || a.depth == 5120 || a.depth == 17408) &&
      a.rows > 0 && a.alpha == 1.f && dense(a.left) && a.left.stride[1] == 1 &&
      dense(a.right) && a.out.rank == 2 && a.out.type == kBangBF16 &&
      a.out.stride[1] == 1 && (a.rows == 1 || a.out.stride[0] == 8)) {
    const int tiles = (a.rows + projection_rows - 1) / projection_rows;
    const cnrtDim3_t tasks = {static_cast<unsigned>(tiles * 8), 1, 1};
    project_eight<<<tasks, cnrtFuncTypeBlock, queue>>>(a);
    check_bang_launch();
    return;
  }
  matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm.h>
namespace {
struct Native final : MatrixProduct<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.a.dtype() != DataType::kFloat16 && a.a.dtype() != DataType::kBFloat16)
      return Support::No("reduced GEMM requires FP16 or BF16 left operand");
    // Both flags grant permission. A single FP32 reduction is valid under
    // every reduced-storage policy, even when split-K is explicitly disabled.
    return accepts(ctx, a, a.a, a.y, v.trans_a.value_or(0));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_gemm_reduced(describe(a.a, a.b, a.y, nullptr, v.alpha.value_or(1.f), 0.f,
                                      v.trans_a.value_or(0), v.trans_b.value_or(0)),
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
