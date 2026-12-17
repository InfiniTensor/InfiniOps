#ifndef INFINI_OPS_MOORE_LOW_PRECISION_CUH_
#define INFINI_OPS_MOORE_LOW_PRECISION_CUH_

#include <musa_runtime.h>

#include <cmath>
#include <cstdint>

namespace infini::ops::moore_low_precision {
__device__ inline float DecodeE8m0(uint8_t byte) {
  return byte == 255
             ? NAN
             : __int_as_float(byte ? static_cast<int>(byte) << 23 : 0x00400000);
}

__device__ inline float DecodeE2m1(uint8_t nibble) {
  const float values[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  return copysignf(values[nibble & 7], nibble & 8 ? -1.0f : 1.0f);
}

__device__ inline float RoundE2m1(float value) {
  const float values[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  const float magnitude = fabsf(value);
  int best = 0;
  float distance = magnitude;
  for (int i = 1; i < 8; ++i) {
    const float next = fabsf(magnitude - values[i]);
    if (next < distance || (next == distance && !(i & 1))) {
      best = i;
      distance = next;
    }
  }
  return copysignf(values[best], value);
}

__device__ inline float DecodeE4m3(uint8_t byte) {
  const int magnitude = byte & 127;
  const int exponent = magnitude >> 3, mantissa = magnitude & 7;
  const float value = magnitude == 127 ? NAN
                      : exponent == 0
                          ? ldexpf(static_cast<float>(mantissa), -9)
                          : ldexpf(1.0f + mantissa * 0.125f, exponent - 7);
  return copysignf(value, byte & 128 ? -1.0f : 1.0f);
}
}  // namespace infini::ops::moore_low_precision
#endif
