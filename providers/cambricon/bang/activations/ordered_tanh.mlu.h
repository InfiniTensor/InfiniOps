#pragma once
#include <bang.h>

namespace infini::ops::cambricon {

// cncc 5.7.2 scalar tanhf uses division, while vector tanh uses a
// reciprocal on the exponential interval. Replicate the scalar operations
// there. Keep libdevice's polynomial, signed zeros, saturation and NaNs.
template <int capacity>
__mlu_device__ void ordered_tanh(float *arg, int n) {
  __nram__ float magnitude[capacity], exponential[capacity], one[capacity];
  __bang_abs(magnitude, arg, n);
  __bang_mul_scalar(exponential, magnitude, 0x1.715476p+1f, n);
  __cn_vector_exp2_f32(n, exponential, exponential);
  __bang_add_scalar(exponential, exponential, 1.f, n);
  __bang_write_value(one, n, 1.f);
  __cn_vector_div_f32_rn(n, exponential, one, exponential);
  __bang_add(exponential, exponential, exponential, n);
  __bang_sub(exponential, one, exponential, n);
  __cn_vector_tanh_f32(n, arg, arg);

  // Magnitude bits order nonnegative FP32 values. Blend with integer
  // masks to preserve every payload outside the exponential interval.
  auto *mask = reinterpret_cast<unsigned *>(magnitude);
  auto *tmp = reinterpret_cast<unsigned *>(one);
  auto *bits = reinterpret_cast<unsigned *>(arg);
  auto *value = reinterpret_cast<unsigned *>(exponential);
  __bang_gt_scalar(tmp, mask, 0x3f199999u, n);
  __bang_le_scalar(mask, mask, 0x41102cb3u, n);
  __bang_band(mask, mask, tmp, n);
  __bang_band_scalar(tmp, bits, 0x80000000u, n);
  __bang_bor(value, value, tmp, n);
  __bang_bxor(value, value, bits, n);
  __bang_mul(value, value, mask, n);
  __bang_bxor(bits, bits, value, n);
}

} // namespace infini::ops::cambricon
