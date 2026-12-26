#pragma once
#include "../matrix.h"

namespace {
// matrix_view has already applied transposes and normalized broadcast strides.
// Keep the original provider's type, span and precision checks.
inline bool short_bmm_layout(const BangProduct &p) {
  const auto &a = p.left, &b = p.right, &y = p.out;
  if (p.rows != 72 || p.cols != 4 || p.depth != 4 || p.alpha != 1.f || p.beta != 0.f ||
      a.rank != 3 || b.rank != 3 || y.rank != 3 || y.shape[0] != 16 ||
      a.type != kBangBF16 || b.type != kBangBF16 || y.type != kBangBF16 ||
      y.stride[0] != 288 || y.stride[1] != 4 || y.stride[2] != 1)
    return false;
  const bool dense = a.stride[1] == 4 && a.stride[2] == 1;
  const bool columns = a.stride[1] == 1 && (a.stride[2] == 72 || a.stride[2] == 1152);
  const bool square = (b.stride[1] == 4 && b.stride[2] == 1) ||
                      (b.stride[1] == 1 && b.stride[2] == 4);
  return (dense || columns) && square;
}

#ifdef INFINIOPS_BANG_DEVICE
// One task owns all 72 rows of one product. Stage each operand once and
// vectorize independent rows, preserving the four FP32 additions in K order.
__mlu_global__ void short_bmm(BangProduct p) {
  using Word = unsigned short;
  constexpr int rows = 72, pitch = 96;
  __nram__ Word raw[4 * pitch], weights[16];
  __nram__ float left[4 * pitch], result[4 * pitch], tmp[4 * pitch], term[pitch];
  const auto *a = static_cast<const Word *>(p.left.data) + taskId * p.left.stride[0];
  const auto *b = static_cast<const Word *>(p.right.data) + taskId * p.right.stride[0];
  __memcpy(weights, b, sizeof(weights), GDRAM2NRAM);
  __bang_write_value(raw, 4 * pitch, Word(0));
  if (p.left.stride[2] == 1) {
    __memcpy(raw, a, rows * 4 * sizeof(Word), GDRAM2NRAM);
    __bang_bfloat162float(tmp, reinterpret_cast<bfloat16_t *>(raw), 4 * pitch);
    __bang_transpose(left, tmp, pitch, 4);
  } else {
    __memcpy(raw, a, rows * sizeof(Word), GDRAM2NRAM,
             pitch * sizeof(Word), p.left.stride[2] * sizeof(Word), 3);
    __bang_bfloat162float(left, reinterpret_cast<bfloat16_t *>(raw), 4 * pitch);
  }
  __bang_write_value(result, 4 * pitch, 0.f);
  for (int j = 0; j < 4; ++j) {
    float *column = result + j * pitch;
    for (int k = 0; k < 4; ++k) {
      const float w = unpack_bf16(weights[k * p.right.stride[1] + j * p.right.stride[2]]);
      __bang_mul_scalar(term, left + k * pitch, w, pitch);
      __bang_add(column, column, term, pitch);
    }
  }
  __bang_transpose(tmp, result, 4, pitch);
  __bang_float2bfloat16_rn(reinterpret_cast<bfloat16_t *>(raw), tmp, 4 * pitch);
  // Match pack_bf16 even when the converter preserves a NaN sign or payload.
  // The two FP32 tiles are dead. For each NaN, XOR in (raw ^ 0x7fc0).
  auto *mask = reinterpret_cast<Word *>(left);
  auto *delta = reinterpret_cast<Word *>(result);
  __bang_band_scalar(mask, raw, Word(0x7fff), 4 * pitch);
  __bang_gt_scalar(mask, mask, Word(0x7f80), 4 * pitch);
  __bang_bxor_scalar(delta, raw, Word(0x7fc0), 4 * pitch);
  __bang_mul(delta, delta, mask, 4 * pitch);
  __bang_bxor(raw, raw, delta, 4 * pitch);
  auto *y = static_cast<Word *>(p.out.data) + taskId * rows * 4;
  __memcpy(y, raw, rows * 4 * sizeof(Word), NRAM2GDRAM);
}

inline bool launch_short_bmm(const BangProduct &p, cnrtQueue_t queue) {
  if (!short_bmm_layout(p)) return false;
  const cnrtDim3_t grid = {16, 1, 1};
  short_bmm<<<grid, cnrtFuncTypeBlock, queue>>>(p);
  check_bang_launch();
  return true;
}
#endif
} // namespace
