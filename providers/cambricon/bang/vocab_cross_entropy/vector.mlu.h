#pragma once

#include "ordered.mlu.h"

namespace infini::ops::cambricon {
namespace {
// One fast forward task owns a row. Backward tiles are independent,
// so short batches and partial waves can share the work across cores.
// Keep the row maximum and reciprocal separate, including for invalid labels.
constexpr int block_size = 65536;
template<bool backward, bool ordered>
__mlu_global__ void vector_rows(Vocab a) {
  __nram__ float data[block_size], peak[32], stats[3];
  __nram__ unsigned target[2];
  const int tiles = backward ? (a.width + block_size - 1) / block_size : 1;
  for (int job = taskId; job < a.rows * tiles; job += taskDim) {
    const int r = job / tiles;
    __memcpy(target, a.targets + 2 * r, 8, GDRAM2NRAM);
    const int label = !target[1] && target[0] < static_cast<unsigned>(a.width)
                          ? static_cast<int>(target[0]) : -1;
    const int offset = r * a.width;
    float maximum = -INFINITY;
    float selected = NAN;
    if constexpr (backward) {
      __memcpy(stats, a.maxima + r, 4, GDRAM2NRAM);
      __memcpy(stats + 1, a.inverse + r, 4, GDRAM2NRAM);
      __memcpy(stats + 2, a.grad + r, 4, GDRAM2NRAM);
      maximum = stats[0];
    } else {
      // Visit the first tile last so the sum pass can reuse its logits.
      const int last = (a.width - 1) / block_size * block_size;
      for (int i = last; i >= 0; i -= block_size) {
        const int n = a.width - i < block_size ? a.width - i : block_size;
        const int padded = (n + 63) / 64 * 64;
        if (n != padded) __bang_write_value(data + padded - 64, 64, -INFINITY);
        __memcpy(data, a.x + offset + i, 4 * n, GDRAM2NRAM);
        __bang_nan_argmax(peak, data, padded);
        if (peak[0] >= maximum || peak[0] != peak[0]) maximum = peak[0];
        if (label >= i && label < i + n) selected = data[label - i];
      }
    }
    float sum = 0.f, residual = 0.f;
    const int begin = backward ? (job % tiles) * block_size : 0;
    for (int i = begin; i < a.width; i += block_size) {
      const int n = a.width - i < block_size ? a.width - i : block_size;
      const int padded = (n + 63) / 64 * 64;
      if (backward || i != 0) {
        if (n != padded) __bang_write_value(data + padded - 64, 64, -INFINITY);
        __memcpy(data, a.x + offset + i, 4 * n, GDRAM2NRAM);
      }
      __bang_add_scalar(data, data, -maximum, padded);
      // __bang_exp is the fast approximation. Use the full FP32
      // exponential on MLU cores for the scalar-order variant.
      if constexpr (ordered) __cn_vector_exp_f32(padded, data, data);
      else __bang_exp(data, data, padded);
      if constexpr (backward) {
        if (label < 0) {
          __bang_write_value(data, padded, NAN);
        } else {
          __bang_mul_scalar(data, data, stats[1], padded);
          if (label >= i && label < i + n) data[label - i] -= 1.f;
          __bang_mul_scalar(data, data, stats[2], padded);
        }
        __memcpy(a.dx + offset + i, data, 4 * n, NRAM2GDRAM);
        break;
      } else {
        // A single long vector sum can lose many small terms next to a
        // dominant logit. Use a balanced FP32 tree and compensate between tiles.
        int active = padded;
        for (int half_size = block_size / 2; half_size >= 64; half_size /= 2) {
          if (active > half_size) {
            __bang_add(data, data, data + half_size, active - half_size);
            active = half_size;
          }
        }
        const float term = __bang_sum(data, 64) - residual;
        const float next = sum + term;
        residual = (next - sum) - term;
        sum = next;
      }
    }
    if constexpr (!backward) {
      stats[0] = maximum;
      stats[1] = 1.f / sum;
      stats[2] = label < 0 ? NAN : (maximum - selected) + logf(sum);
      __memcpy(a.maxima + r, stats, 4, NRAM2GDRAM);
      __memcpy(a.inverse + r, stats + 1, 4, NRAM2GDRAM);
      __memcpy(a.loss + r, stats + 2, 4, NRAM2GDRAM);
    }
  }
}
template<bool ordered>
void launch_rows(Vocab a, cnrtQueue_t queue) {
  if (!a.rows) return;
  // jobs <= rows * width, already qualified for int indexing.
  const int jobs = a.dx ? a.rows * ((a.width + block_size - 1) / block_size) : a.rows;
  constexpr int limit = 32;
  const cnrtDim3_t grid{static_cast<unsigned>(jobs < limit ? jobs : limit), 1, 1};
  if (a.dx) vector_rows<true, ordered><<<grid, cnrtFuncTypeBlock, queue>>>(a);
  else if constexpr (ordered) {
    // Interleave enough rows to fill a wave, bounded by NRAM per core.
    if (a.rows <= limit) ordered_forward<1><<<grid, cnrtFuncTypeBlock, queue>>>(a);
    else if (a.rows <= 2 * limit) ordered_forward<2><<<grid, cnrtFuncTypeBlock, queue>>>(a);
    else if (a.rows <= 3 * limit) ordered_forward<3><<<grid, cnrtFuncTypeBlock, queue>>>(a);
    else ordered_forward<4><<<grid, cnrtFuncTypeBlock, queue>>>(a);
  } else vector_rows<false, false><<<grid, cnrtFuncTypeBlock, queue>>>(a);
  if (cnrtGetLastError() != cnrtSuccess)
    throw std::runtime_error("BANG vector vocabulary cross entropy launch");
}
} // namespace

void vocab_vector(Vocab a, cnrtQueue_t queue) { launch_rows<false>(a, queue); }
void vocab_ordered(Vocab a, cnrtQueue_t queue) { launch_rows<true>(a, queue); }
} // namespace infini::ops::cambricon
