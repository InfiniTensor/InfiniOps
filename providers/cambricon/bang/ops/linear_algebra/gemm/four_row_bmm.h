#pragma once
#include "../../matrix.h"

// Only metadata is prepared. Plan validates shape, strides and attributes
// before each execution; addresses and the queue always come from that call.
struct FourRowBmm {
  enum Kind { none, rows, columns, scores, small } kind;
  int batches, batch_a, batch_b, pitch_a, pitch_b;
};

void launch_four_row_bmm(FourRowBmm, const void *, const void *, void *, cnrtQueue_t);

#ifndef INFINIOPS_BANG_DEVICE
namespace {
inline FourRowBmm four_row_layout(const BangProduct &p) {
  const auto &a = p.left, &b = p.right, &y = p.out;
  if (p.alpha != 1.f || p.beta != 0.f || a.rank != 3 || b.rank != 3 || y.rank != 3 ||
      a.type != kBangBF16 || b.type != kBangBF16 || y.type != kBangBF16 ||
      y.shape[0] < 1 || y.shape[0] > 4096 || y.stride[2] != 1 || y.stride[1] != p.cols ||
      (y.shape[0] > 1 && y.stride[0] != p.rows * p.cols))
    return {};

  // Larger batches flatten multiple independent head groups. A task
  // still owns one projection or a pair of scores. Only accept packed
  // panels here, leaving the original small pitched domain unchanged.
  if (y.shape[0] > 32 &&
      (a.stride[0] != a.shape[1] * a.shape[2] ||
       b.stride[0] != b.shape[1] * b.shape[2] ||
       !((a.stride[2] == 1 && a.stride[1] == a.shape[2]) ||
         (a.stride[1] == 1 && a.stride[2] == a.shape[1])) ||
       !((b.stride[2] == 1 && b.stride[1] == b.shape[2]) ||
         (b.stride[1] == 1 && b.stride[2] == b.shape[1]))))
    return {};

  // matrix_view normalized transposes and broadcasts. A slice can retain
  // the parent panel pitch even when its batch count changes.
  auto panel = [](int row, int col) {
    return col == 1 && row >= 72 && row <= 32 * 72 && row % 72 == 0;
  };
  auto square = [](int row, int col) {
    return (row == 4 && col == 1) || (row == 1 && col == 4);
  };
  const int ar = a.stride[1], ac = a.stride[2], br = b.stride[1], bc = b.stride[2];
  FourRowBmm m{FourRowBmm::none, y.shape[0], a.stride[0], b.stride[0], ar, br};
  if (p.rows == 4 && p.cols == 72 && p.depth == 4 && square(ar, ac) && panel(br, bc)) {
    m.kind = FourRowBmm::rows;
  } else if (p.rows == 72 && p.cols == 4 && p.depth == 4 && square(br, bc) &&
             (panel(ac, ar) || (ar == 4 && ac == 1))) {
    m.kind = FourRowBmm::columns;
    m.pitch_a = ac;
    m.pitch_b = bc;
  } else if (p.rows == 4 && p.cols == 4 && p.depth == 72 && panel(ar, ac) && panel(bc, br)) {
    m.kind = FourRowBmm::scores;
    m.pitch_b = bc;
  } else if (p.rows == 4 && p.cols == 4 && p.depth == 4 && square(ar, ac) && br == 4 && bc == 1) {
    m.kind = FourRowBmm::small;
  }
  return m;
}
} // namespace
#else
namespace {
using Word = unsigned short;
struct BoundFourRow {
  const Word *a, *b;
  Word *out;
  FourRowBmm layout;
};

// Mask off the sign and exclude infinity. For NaNs, XOR in the difference
// to canonical 0x7fc0, matching pack_bf16 even if conversion retains payloads.
template<int N>
__mlu_func__ void narrow_tile(Word *dst, float *src, Word *mask, Word *delta) {
  __bang_float2bfloat16_rn(reinterpret_cast<bfloat16_t *>(dst), src, N);
  __bang_band_scalar(mask, dst, Word(0x7fff), N);
  __bang_gt_scalar(mask, mask, Word(0x7f80), N);
  __bang_bxor_scalar(delta, dst, Word(0x7fc0), N);
  __bang_mul(delta, delta, mask, N);
  __bang_bxor(dst, dst, delta, N);
}

template<int width>
__mlu_func__ void fetch_panel(Word *buf, const Word *x, int stride) {
  constexpr int pitch = width == 4 ? 32 : 96;
  __memcpy_async(buf, x, width * sizeof(Word), GDRAM2NRAM,
                 pitch * sizeof(Word), stride * sizeof(Word), 3);
}

// Compute either W X or (W X)^T. Each K step updates all four rows with
// one vector add. Do not reassociate the sum, including the initial +0.
template<bool Columns, int row, int width = 72>
__mlu_global__ void four_row_project(BoundFourRow p) {
  constexpr int pitch = width == 4 ? 32 : 96;
  constexpr int tile = 4 * pitch;
  if (__is_mpu()) return;
  const auto m = p.layout;
  auto *w = p.a, *x = p.b;
  auto *y = p.out;
  __nram__ Word raw[tile], weight[16], mask[tile], delta[tile];
  __nram__ float panel[tile], term[tile], sum[tile];
  constexpr int col = row == 4 ? 1 : 4;
  // For columns the launcher passes B as W and A as X, so W = B^T.
  const int step = Columns ? m.pitch_a : m.pitch_b;
  w += taskId * (Columns ? m.batch_b : m.batch_a);
  x += taskId * (Columns ? m.batch_a : m.batch_b);
  y += taskId * 4 * width;
  __bang_write_value(raw, tile, Word(0));
  __memcpy_async(weight, w, sizeof(weight), GDRAM2NRAM);
  if (Columns && step == 1) {
    __memcpy_async(raw, x, 288 * sizeof(Word), GDRAM2NRAM);
    __sync_io();
    __bang_bfloat162float(term, reinterpret_cast<bfloat16_t *>(raw), tile);
    __bang_transpose(panel, term, pitch, 4);
  } else {
    fetch_panel<width>(raw, x, step);
    __sync_io();
    __bang_bfloat162float(panel, reinterpret_cast<bfloat16_t *>(raw), tile);
  }
  __bang_write_value(sum, tile, 0.f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      __bang_mul_scalar(term + j * pitch, panel + k * pitch,
                        unpack_bf16(weight[j * row + k * col]), pitch);
    __bang_add(sum, sum, term, tile);
  }
  narrow_tile<tile>(raw, sum, mask, delta);
  if (Columns) {
    __bang_transpose(mask, raw, 4, pitch);
  } else {
    __memcpy(mask, raw, width * sizeof(Word), NRAM2NRAM,
             width * sizeof(Word), pitch * sizeof(Word), 3);
  }
  __memcpy(y, mask, 4 * width * sizeof(Word), NRAM2GDRAM);
}

// Two 4x4 scores fill one 32-lane vector. An odd tail is padded only
// in NRAM. Store just sixteen words for the last unpaired matrix.
__mlu_global__ void paired_scores(BoundFourRow p) {
  if (__is_mpu()) return;
  constexpr int pitch = 96, tile = 4 * pitch;
  const FourRowBmm m = p.layout;
  __nram__ Word raw[4 * tile], mask[64], delta[64];
  __nram__ float data[4 * tile], products[32 * pitch], terms[32 * pitch], sum[64];
  const int batch = taskId * 2;
  const int count = batch + 1 < m.batches ? 2 : 1;
  __bang_write_value(raw, 4 * tile, Word(0));
  for (int t = 0; t < count; ++t) {
    fetch_panel<72>(raw + t * tile, p.a + (batch + t) * m.batch_a, m.pitch_a);
    fetch_panel<72>(raw + (2 + t) * tile, p.b + (batch + t) * m.batch_b, m.pitch_b);
  }
  __sync_io();
  __bang_bfloat162float(data, reinterpret_cast<bfloat16_t *>(raw), 4 * tile);
#pragma unroll
  for (int t = 0; t < 2; ++t)
    for (int i = 0; i < 4; ++i)
      __bang_cycle_mul(products + (4 * t + i) * tile, data + (2 + t) * tile,
                       data + t * tile + i * pitch, tile, pitch);
  __bang_transpose(terms, products, 32, pitch);
  __bang_write_value(sum, 64, 0.f);
  for (int k = 0; k < 72; ++k)
    __bang_add(sum, sum, terms + k * 32, 32);
  narrow_tile<64>(raw, sum, mask, delta);
  __memcpy(p.out + batch * 16, raw, count * 16 * sizeof(Word), NRAM2GDRAM);
}
} // namespace

void launch_four_row_bmm(FourRowBmm m, const void *left, const void *right,
                         void *out, cnrtQueue_t q) {
  const auto *a = static_cast<const Word *>(left), *b = static_cast<const Word *>(right);
  auto *y = static_cast<Word *>(out);
  // A full group uses four IPUs per cluster. Partial groups launch only
  // the required blocks, so no task can access a batch past the tail.
  const unsigned tasks = m.kind == FourRowBmm::scores ? (m.batches + 1) / 2 : m.batches;
  const auto kind = tasks % 4 == 0 ? cnrtFuncTypeUnion1 : cnrtFuncTypeBlock;
  const auto grid = tasks % 4 == 0 ? cnrtDim3_t{4, tasks / 4, 1} : cnrtDim3_t{tasks, 1, 1};
  BoundFourRow args{a, b, y, m};
  if (m.kind == FourRowBmm::scores) {
    paired_scores<<<grid, kind, q>>>(args);
  } else if (m.kind == FourRowBmm::small) {
    if (m.pitch_a == 1) four_row_project<false, 1, 4><<<grid, kind, q>>>(args);
    else four_row_project<false, 4, 4><<<grid, kind, q>>>(args);
  } else if (m.kind == FourRowBmm::columns) {
    args.a = b;
    args.b = a;
    if (m.pitch_b == 1) four_row_project<true, 1><<<grid, kind, q>>>(args);
    else four_row_project<true, 4><<<grid, kind, q>>>(args);
  } else {
    if (m.pitch_a == 1) four_row_project<false, 1><<<grid, kind, q>>>(args);
    else four_row_project<false, 4><<<grid, kind, q>>>(args);
  }
  check_bang_launch();
}
#endif
