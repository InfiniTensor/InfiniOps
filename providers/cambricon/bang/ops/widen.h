#pragma once

namespace {
// Convert the significand exactly with integer operations on devices without
// native FP64 arithmetic. Signed zeros and subnormal inputs must survive.
__mlu_func__ void widen_float(unsigned x, unsigned *dst) {
  const unsigned sign = x & 0x80000000U;
  int e = (x >> 23) & 255;
  unsigned f = x & 0x7fffff;
  if (e == 0) {
    if (!f) { dst[0] = 0; dst[1] = sign; return; }
    e = 1;
    while (!(f & 0x800000)) {
      f <<= 1;
      --e;
    }
    f &= 0x7fffff;
  }
  const auto exponent = e == 255 ? 2047 : e + 896;
  // Two little-endian 32-bit words avoid unsupported 64-bit shifts.
  dst[0] = f << 29;
  dst[1] = sign | (unsigned(exponent) << 20) | (f >> 3);
}
} // namespace
