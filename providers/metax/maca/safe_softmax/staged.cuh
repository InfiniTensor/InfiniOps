#pragma once
#include <cfloat>
#include <cmath>

// Keep the stages independent of the block reduction. The caller supplies
// the very same BlockMax and BlockSum as the ordinary dense FP32 plan.
#ifndef INFINIOPS_STAGED_DEVICE
#define INFINIOPS_STAGED_DEVICE __device__
#endif
namespace infini::ops::metax::safe_rows {
constexpr unsigned columns = 4096;

template<unsigned Block> struct Stripe {
  static_assert(columns % Block == 0);
  float values[columns / Block];

  INFINIOPS_STAGED_DEVICE float load(const float *row, unsigned lane, bool &visible) {
    float peak = -FLT_MAX;
    visible = false;
#pragma unroll
    for (unsigned i = 0; i < columns / Block; ++i) {
      const float x = row[lane + i * Block];
      values[i] = x;
      visible |= x != -INFINITY; // Also true for NaN and the lowest finite FP32.
      peak = peak > x ? peak : x;
    }
    return peak;
  }

  // A previous register-only implementation changed finite output bits.
  // Materialize each exponential as FP32 before summing and dividing, as
  // in SoftmaxRows. Each lane reads only its own bank of the shared row.
  INFINIOPS_STAGED_DEVICE float stage(volatile float *row, unsigned lane, float peak) const {
    float sum = 0.f;
#pragma unroll
    for (unsigned i = 0; i < columns / Block; ++i) {
      const unsigned index = lane + i * Block;
      row[index] = expf(values[i] - peak);
      sum += row[index];
    }
    return sum;
  }

  INFINIOPS_STAGED_DEVICE void store(float *out, const volatile float *row, unsigned lane,
                        float total, bool visible) const {
#pragma unroll
    for (unsigned i = 0; i < columns / Block; ++i) {
      const unsigned index = lane + i * Block;
      out[index] = visible ? row[index] / total : 0.f;
    }
  }
};
} // namespace infini::ops::metax::safe_rows
#undef INFINIOPS_STAGED_DEVICE
