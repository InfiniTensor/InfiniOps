#pragma once

namespace infini::ops::cambricon {
namespace {
// Scalar comparison keeps the first signed zero on ties and the last
// NaN. Traverse tiles backwards and recover those values from the input.
__mlu_func__ float update_maximum(float current, float peak, const float *x, int n) {
  if (current != current || peak < current) return current;
  if (peak != peak) {
    for (int j = n - 1; j >= 0; --j)
      if (x[j] != x[j]) return x[j];
  } else if (peak == 0.f) {
    for (int j = 0; j < n; ++j)
      if (x[j] == 0.f) return x[j];
  }
  return peak;
}

// Forward streams independent rows through the same core. Interleave
// Kahan chains across rows, never across columns within one row.
template<int lanes>
__mlu_global__ void ordered_forward(Vocab a) {
  constexpr int tile = 16384;
  __nram__ float x[lanes][tile], peak[32], stats[3];
  __nram__ unsigned id[2];
  for (int base = taskId * lanes; base < a.rows; base += taskDim * lanes) {
    const int valid = a.rows - base < lanes ? a.rows - base : lanes;
    float maxima[lanes], chosen[lanes];
    int target[lanes];
    for (int k = 0; k < valid; ++k) {
      const int r = base + k;
      __memcpy(id, a.targets + 2 * r, 8, GDRAM2NRAM);
      const int label = !id[1] && id[0] < static_cast<unsigned>(a.width)
                            ? static_cast<int>(id[0]) : -1;
      target[k] = label;
      float maximum = -INFINITY;
      float selected = NAN;
      float *data = x[k];
      // Reverse tile order leaves the first tile resident for the sum.
      for (int i = (a.width - 1) / tile * tile; i >= 0; i -= tile) {
        const int n = a.width - i < tile ? a.width - i : tile;
        const int padded = (n + 63) / 64 * 64;
        if (n != padded) __bang_write_value(data + padded - 64, 64, -INFINITY);
        __memcpy(data, a.x + r * a.width + i, 4 * n, GDRAM2NRAM);
        __bang_nan_argmax(peak, data, padded);
        maximum = update_maximum(maximum, peak[0], data, n);
        if (label >= i && label < i + n) selected = data[label - i];
      }
      maxima[k] = maximum;
      chosen[k] = selected;
    }
    float sum[lanes] = {}, residual[lanes] = {};
    for (int i = 0; i < a.width; i += tile) {
      const int n = a.width - i < tile ? a.width - i : tile;
      const int padded = (n + 63) / 64 * 64;
      for (int k = 0; k < valid; ++k) {
        float *data = x[k];
        if (i != 0) {
          if (n != padded) __bang_write_value(data + padded - 64, 64, -INFINITY);
          __memcpy(data, a.x + (base + k) * a.width + i, 4 * n, GDRAM2NRAM);
        }
        __bang_add_scalar(data, data, -maxima[k], padded);
        __cn_vector_exp_f32(padded, data, data);
      }
      // Only dummy lanes may consume zeros. Never add padded columns
      // to a real row. Even a zero can affect its running compensation.
      for (int k = valid; k < lanes; ++k) __bang_write_value(x[k], padded, 0.f);
#pragma unroll 4
      for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int k = 0; k < lanes; ++k) {
          const float term = x[k][j] - residual[k];
          const float next = sum[k] + term;
          residual[k] = (next - sum[k]) - term;
          sum[k] = next;
        }
      }
    }
#pragma unroll
    for (int k = 0; k < lanes; ++k) {
      if (k < valid) {
        stats[0] = maxima[k];
        stats[1] = 1.f / sum[k];
        stats[2] = target[k] < 0 ? NAN : (maxima[k] - chosen[k]) + logf(sum[k]);
        __memcpy(a.maxima + base + k, stats, 4, NRAM2GDRAM);
        __memcpy(a.inverse + base + k, stats + 1, 4, NRAM2GDRAM);
        __memcpy(a.loss + base + k, stats + 2, 4, NRAM2GDRAM);
      }
    }
  }
}
} // namespace
} // namespace infini::ops::cambricon
