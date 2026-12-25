#pragma once

// 910B2C has no native binary64 vector instructions. These routines keep the
// 53-bit significand on the scalar unit and only touch GM via integer loads.
// Exponents below use the IEEE bias. Arithmetic retains guard/round/sticky
// bits until the final round-to-nearest-even, including gradual underflow.
namespace infini_vector::f64 {
using Word = uint64_t;
constexpr Word sign = Word(1) << 63;
constexpr Word unit = Word(1) << 52;
constexpr Word inf = Word(2047) << 52;
constexpr Word qnan = inf | (unit >> 1);
constexpr Word one = Word(1023) << 52;

__aicore__ inline Word shift(Word x, int n) {
  if (n <= 0) return x;
  if (n >= 64) return x != 0;
  return (x >> n) | ((x << (64 - n)) != 0);
}
__aicore__ inline Word mantissa(Word a) {
  return (a & (unit - 1)) | (a >= unit ? unit : 0);
}
__aicore__ inline int exponent(Word a) { return a < unit ? 1 : int(a >> 52); }
__aicore__ inline Word pack(Word s, int e, Word m) {
  if (!m) return s;
  if (m >= (unit << 4)) { m = shift(m, 1); ++e; }
  while (m < (unit << 3) && e > 1) { m <<= 1; --e; }
  if (e < 1) { m = shift(m, 1 - e); e = 1; }
  m = (m + 3 + ((m >> 3) & 1)) >> 3;
  return s | (e >= 2047 ? inf : (Word(e - 1) << 52) + m);
}
__aicore__ inline Word add(Word a, Word b) {
  if ((a & ~sign) < (b & ~sign)) { Word t = a; a = b; b = t; }
  Word x = a & ~sign, y = b & ~sign;
  bool opposite = ((a ^ b) & sign) != 0;
  if (x >= inf) return x > inf || (opposite && y == inf) ? qnan : a;
  if (x == y && opposite) return 0;
  Word l = mantissa(x) << 3;
  Word r = shift(mantissa(y) << 3, exponent(x) - exponent(y));
  return pack(a & sign, exponent(x), opposite ? l - r : l + r);
}
__aicore__ inline Word sub(Word a, Word b) { return add(a, b ^ sign); }
__aicore__ inline Word mul(Word a, Word b) {
  Word s = (a ^ b) & sign;
  a &= ~sign; b &= ~sign;
  if (a > inf || b > inf || (!a && b == inf) || (!b && a == inf)) return qnan;
  if (a == inf || b == inf) return s | inf;
  if (!a || !b) return s;
  int e = exponent(a) + exponent(b) - 1023;
  Word x = mantissa(a), y = mantissa(b);
  while (x < unit) { x <<= 1; --e; }
  while (y < unit) { y <<= 1; --e; }
  // Split into 26+27 bits. Discard only bits below the sticky position.
  constexpr Word mask = (Word(1) << 26) - 1;
  Word x0 = x & mask, x1 = x >> 26, y0 = y & mask, y1 = y >> 26;
  Word low = x0 * y0;
  Word cross = x1 * y0 + x0 * y1 + (low >> 26);
  Word m = (x1 * y1 << 3) + (cross >> 23);
  return pack(s, e, m | ((low & mask) != 0 || (cross & (mask >> 3)) != 0));
}
__aicore__ inline Word divide(Word a, Word b) {
  Word s = (a ^ b) & sign;
  a &= ~sign; b &= ~sign;
  if (a > inf || b > inf || (!a && !b) || (a == inf && b == inf)) return qnan;
  if (a == inf || !b) return s | inf;
  if (!a || b == inf) return s;
  int e = exponent(a) - exponent(b) + 1023;
  Word x = mantissa(a), y = mantissa(b);
  while (x < unit) { x <<= 1; --e; }
  while (y < unit) { y <<= 1; ++e; }
  if (x < y) { x <<= 1; --e; }
  Word quotient = 0;
  for (int i = 0; i < 56; ++i) {
    quotient <<= 1;
    if (x >= y) { x -= y; quotient |= 1; }
    x <<= 1;
  }
  return pack(s, e, quotient | (x != 0));
}
__aicore__ inline Word integer(int64_t x) {
  Word m = x < 0 ? Word(0) - Word(x) : Word(x);
  int e = 1075;
  while (m >= (unit << 1)) { m = shift(m, 1); ++e; }
  return pack(x < 0 ? sign : 0, e, m << 3);
}
__aicore__ inline Word root(Word a) {
  if (!(a & ~sign) || a == inf) return a;
  if (a & sign || a > inf) return qnan;
  Word m = mantissa(a);
  int e = exponent(a) - 1023;
  while (m < unit) { m <<= 1; --e; }
  if (e % 2) { m <<= 1; --e; }
  // Restoring integer square root of the scaled significand.
  Word r = 0, left = 0;
  for (int i = 0; i < 53; ++i) {
    left = (left << 2) | (m >> 52);
    m = (m & (unit - 1)) << 2;
    r <<= 1;
    Word trial = (r << 1) + 1;
    if (left >= trial) { left -= trial; ++r; }
  }
  return (Word(e / 2 + 1022) << 52) + r + (left > r);
}
__aicore__ inline Word from_float(float v) {
  Bits x;
  x.f = v;
  Word s = Word(x.u >> 31) << 63;
  int e = int(x.u >> 23) & 255;
  Word m = x.u & 0x7fffffU;
  if (e == 255) return s | inf | (m << 29);
  if (!e) return pack(s, 897, m << 32);
  return s | (Word(e + 896) << 52) | (m << 29);
}
__aicore__ inline float to_float(Word a) {
  Bits x;
  x.u = uint32_t(a >> 63) << 31;
  a &= ~sign;
  int e = exponent(a) - 896;
  if (e >= 255) x.u |= a > inf ? 0x7fc00000U : 0x7f800000U;
  else {
    Word m = shift(mantissa(a), 26 + (e < 1 ? 1 - e : 0));
    x.u |= ((uint32_t(e > 1 ? e - 1 : 0)) << 23) + uint32_t((m + 3 + ((m >> 3) & 1)) >> 3);
  }
  return x.f;
}
} // namespace infini_vector::f64

namespace infini_vector::f64 {
__aicore__ inline Word key(Word x) {
  Word m = x & ~sign;
  if (m > inf) return ~Word(0);
  return x & sign ? sign - m : sign + m;
}
} // namespace infini_vector::f64

namespace infini_vector::f64 {
// exp(x) = 2^k exp(x-k ln2). Only the choice of k needs a rough estimate.
// The split high part of ln2 is exact after multiplication by a small integer.
__aicore__ inline Word exponential(Word x) {
  Word abs = x & ~sign;
  if (abs > inf) return qnan;
  if (abs >= 0x4088000000000000ULL) return x & sign ? 0 : inf;
  int k = int(to_float(x) * 1.442695f + (x & sign ? -0.5f : 0.5f));
  Word high = mul(integer(k), 0x3fe62e42fee00000ULL);
  Word low = mul(integer(k), 0x3dea39ef35793c76ULL);
  Word r = sub(sub(x, high), low);
  Word sum = one;
  for (int j = 14; j > 0; --j) sum = add(one, divide(mul(r, sum), integer(j)));
  return pack(0, exponent(sum) + k, mantissa(sum) << 3);
}
__aicore__ inline Word sigmoid(Word x) {
  Word tail = exponential(x | sign);
  return divide(x & sign ? tail : one, add(one, tail));
}
__aicore__ inline Word normal_cdf(Word x) {
  Word abs = x & ~sign;
  if (abs > inf) return qnan;
  if (abs >= 0x4044000000000000ULL) return x & sign ? 0 : one;
  constexpr Word half_value = 0x3fe0000000000000ULL;
  Word square = mul(x, x);
  Word density = mul(0x3fd9884533d43651ULL, exponential(mul(square, half_value | sign)));
  if (abs < one + unit) {
    // Integrate the normal density using the power series of CDF / density.
    Word term = one;
    for (int j = 55; j >= 3; j -= 2) term = add(one, divide(mul(term, square), integer(j)));
    return add(half_value, mul(mul(x, density), term));
  }
  // Laplace continued fraction for the smaller tail avoids cancellation.
  Word ratio = 0;
  for (int j = 100; j > 0; --j) ratio = divide(integer(j), add(abs, ratio));
  Word tail = divide(density, add(abs, ratio));
  return x & sign ? tail : sub(one, tail);
}
} // namespace infini_vector::f64
