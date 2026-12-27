#include "../../matrix.h"
#include "four_row_bmm.h"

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

// Stage the smaller operand once per core. Traverse K strictly in order,
// matching matrix_product's FP32 accumulation and BF16 rounding. One
// compact operand is common to skinny projections and both gradients.
constexpr int panel_capacity = 65536;
// When the right panel fits, keep the reduction entirely in NRAM. Rows
// of a transposed input are fetched in aligned groups along the dense
// dimension. No implicit transpose or padding is visible to the caller.
constexpr int row_tile = 32;
constexpr int chunk_capacity = 32768;
__mlu_global__ void tiled_product(BangProduct a, int rows) {
  __nram__ unsigned short panel[panel_capacity], slab[chunk_capacity], values[chunk_capacity];
  const auto *left = static_cast<const unsigned short *>(a.left.data);
  const auto *right = static_cast<const unsigned short *>(a.right.data);
  auto *out = static_cast<unsigned short *>(a.out.data);
  const int right_k = a.right.stride[0], right_col = a.right.stride[1];
  __memcpy(panel, right, a.depth * a.cols * sizeof(unsigned short), GDRAM2NRAM);
  for (int row = taskId * rows; row < a.rows; row += taskDim * rows) {
    if (rows == 1) {
      __memcpy(slab, left + row * a.depth, a.depth * sizeof(unsigned short), GDRAM2NRAM);
    } else {
      for (int k = 0; k < a.depth; ++k)
        __memcpy(slab + k * rows, left + k * a.rows + row,
                 row_tile * sizeof(unsigned short), GDRAM2NRAM);
    }
    for (int j = 0; j < rows; ++j) {
      for (int col = 0; col < a.cols; ++col) {
        float sum = 0.f;
        for (int k = 0; k < a.depth; ++k)
          sum += unpack_bf16(slab[j + k * rows]) * unpack_bf16(panel[k * right_k + col * right_col]);
        values[j * a.cols + col] = pack_bf16(sum);
      }
    }
    __memcpy(out + row * a.cols, values, rows * a.cols * sizeof(unsigned short), NRAM2GDRAM);
  }
}
// A tall, dense pair X[K,M] and Y[K,N] forms a small X^T Y. Split
// across independent columns, keeping K serial for each accumulator.
// Staging the entire right-hand strip avoids per-element GDRAM loads.
constexpr int outer_lanes = 128;
constexpr int outer_depth = 256;
constexpr int outer_rows = 32;
__mlu_global__ void ordered_outer(BangProduct a) {
  using Word = unsigned short;
  __nram__ Word left[outer_depth * outer_rows], strip[outer_depth * outer_lanes];
  __nram__ float values[outer_depth * outer_lanes], product[outer_lanes], sum[outer_lanes];
  __nram__ Word packed[outer_lanes];
  const auto *x = static_cast<const Word *>(a.left.data);
  const auto *y = static_cast<const Word *>(a.right.data);
  auto *z = static_cast<Word *>(a.out.data);
  const int tiles = a.cols / outer_lanes;
  const int col = (taskId % tiles) * outer_lanes;
  const int team = taskId / tiles;
  const int teams = taskDim / tiles;
  __memcpy(left, x, a.rows * a.depth * sizeof(Word), GDRAM2NRAM);
  __memcpy(strip, y + col, outer_lanes * sizeof(Word), GDRAM2NRAM,
           outer_lanes * sizeof(Word), a.cols * sizeof(Word), a.depth - 1);
  __bang_bfloat162float(values, reinterpret_cast<bfloat16_t *>(strip), a.depth * outer_lanes);
  for (int row = team; row < a.rows; row += teams) {
    __bang_write_value(sum, outer_lanes, 0.f);
    for (int k = 0; k < a.depth; ++k) {
      __bang_mul_scalar(product, values + k * outer_lanes,
                        unpack_bf16(left[k * a.rows + row]), outer_lanes);
      __bang_add(sum, sum, product, outer_lanes);
    }
    for (int j = 0; j < outer_lanes; ++j) packed[j] = pack_bf16(sum[j]);
    __memcpy(z + row * a.cols + col, packed, outer_lanes * sizeof(Word), NRAM2GDRAM);
  }
}

__mlu_global__ void skinny_product(BangProduct a, bool cache_left) {
  __nram__ unsigned short panel[panel_capacity];
  const auto *left = static_cast<const unsigned short *>(a.left.data);
  const auto *right = static_cast<const unsigned short *>(a.right.data);
  auto *out = static_cast<unsigned short *>(a.out.data);
  __memcpy(panel, cache_left ? left : right,
           (cache_left ? a.rows : a.cols) * a.depth * sizeof(unsigned short), GDRAM2NRAM);
  const int left_row = a.left.stride[0], left_k = a.left.stride[1];
  const int right_k = a.right.stride[0], right_col = a.right.stride[1];
  for (int i = taskId; i < a.count; i += taskDim) {
    const int x = (i / a.cols) * left_row, y = (i % a.cols) * right_col;
    float sum = 0.f;
    if (cache_left) {
      for (int k = 0; k < a.depth; ++k)
        sum += unpack_bf16(panel[x + k * left_k]) * unpack_bf16(right[y + k * right_k]);
    } else {
      for (int k = 0; k < a.depth; ++k)
        sum += unpack_bf16(left[x + k * left_k]) * unpack_bf16(panel[y + k * right_k]);
    }
    out[i] = pack_bf16(sum);
  }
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
  const int width = a.rows < a.cols ? a.rows : a.cols;
  if (a.depth > 0 && a.count > 0 && a.alpha == 1.f && dense(a.left) && dense(a.right) &&
      dense(a.out) && a.out.stride[1] == 1 && a.out.stride[0] == a.cols &&
      width <= panel_capacity / a.depth && width * a.depth % 8 == 0) {
    if (a.left.stride[0] == 1 && a.right.stride[1] == 1 &&
        a.rows <= outer_rows && a.depth <= outer_depth && a.depth >= 8 &&
        a.cols >= 2 * outer_lanes && a.cols % outer_lanes == 0 &&
        a.cols / outer_lanes <= 32) {
      // Each team must own every strip. A partial final team would repeat
      // rows belonging to team zero when taskDim / tiles rounds down.
      const unsigned tiles = a.cols / outer_lanes;
      const cnrtDim3_t tasks = {32u / tiles * tiles, 1, 1};
      ordered_outer<<<tasks, cnrtFuncTypeBlock, queue>>>(a);
      check_bang_launch();
      return;
    }
    const int rows = a.left.stride[1] == 1 ? 1 : row_tile;
    if (a.cols <= panel_capacity / a.depth && a.cols * a.depth % 8 == 0 &&
        a.rows % rows == 0 && a.depth <= chunk_capacity / rows &&
        a.cols <= chunk_capacity / rows && a.depth * rows % 8 == 0 && a.cols * rows % 8 == 0) {
      tiled_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a, rows);
    } else {
      skinny_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a, a.rows <= a.cols);
    }
  } else {
    matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm.h>
namespace {
struct Native final : MatrixProduct<contracts::Gemm> {
  FourRowBmm layout{};
  Native(const Context &, const Args &a, const Attrs &v) {
    // Avoid building a second descriptor for unrelated batched GEMMs.
    if (a.y.ndim() == 3 && a.y.dtype() == DataType::kBFloat16 &&
        (a.y.size(1) == 4 || a.y.size(2) == 4) && a.a.ndim() == 3 && a.b.ndim() == 3)
      layout = four_row_layout(describe(a.a, a.b, a.y, nullptr, v.alpha.value_or(1.f), 0.f,
                                        v.trans_a.value_or(0), v.trans_b.value_or(0)));
  }
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.a.dtype() != DataType::kFloat16 && a.a.dtype() != DataType::kBFloat16)
      return Support::No("reduced GEMM requires FP16 or BF16 left operand");
    // The scalar fallback has a work cap. Larger packed four-row
    // products never enter it, and still obey all storage/offset bounds.
    if (a.y.ndim() == 3 && a.y.size(0) > 32 && a.y.size(0) <= 4096 &&
        a.a.ndim() == 3 && a.b.ndim() == 3 && (a.y.size(1) == 4 || a.y.size(2) == 4) &&
        domain(ctx, a) &&
        four_row_layout(describe(a.a, a.b, a.y, nullptr, v.alpha.value_or(1.f), 0.f,
                                 v.trans_a.value_or(0), v.trans_b.value_or(0))).kind != FourRowBmm::none)
      return Support::Yes();
    // Both flags grant permission. A single FP32 reduction is valid under
    // every reduced-storage policy, even when split-K is explicitly disabled.
    return accepts(ctx, a, a.a, a.y, v.trans_a.value_or(0));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (layout.kind != FourRowBmm::none)
      return launch_four_row_bmm(layout, a.a.data(), a.b.data(), output_of(a.y),
                                 static_cast<cnrtQueue_t>(ctx.stream));
    launch_bang_gemm_reduced(describe(a.a, a.b, a.y, nullptr, v.alpha.value_or(1.f), 0.f,
                                      v.trans_a.value_or(0), v.trans_b.value_or(0)),
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
