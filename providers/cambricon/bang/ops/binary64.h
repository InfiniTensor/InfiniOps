#pragma once

// MLU590 lacks scalar FP64 arithmetic. Compute IEEE binary64 add and
// multiply on-device with 32-bit limbs. Products and sums each round to
// nearest-even, including gradual underflow. NaNs are canonicalized.
namespace bang_fp64 {
struct Word { unsigned lo, hi; };
constexpr unsigned sign = 0x80000000u, inf = 0x7ff00000u;
__mlu_func__ Word nan_value() { return {0, 0x7ff80000u}; }
__mlu_func__ bool zero(Word a) { return !(a.lo | (a.hi & ~sign)); }
__mlu_func__ bool nan_bits(Word a) {
  return (a.hi & ~sign) >= inf && (a.lo || (a.hi & 0xfffffu));
}
__mlu_func__ Word left(Word a, unsigned n) {
  return {a.lo << n, (a.hi << n) | (a.lo >> (32-n))};
}
__mlu_func__ Word right_jam(Word a, unsigned n) {
  if (n >= 64) return {unsigned(bool(a.hi || a.lo)), 0};
  if (n >= 32) {
    a = {a.hi | unsigned(a.lo != 0), 0};
    n -= 32;
  }
  if (!n) return a;
  const unsigned sticky = (a.lo << (32-n)) != 0;
  return {(a.lo >> n) | (a.hi << (32-n)) | sticky, a.hi >> n};
}
__mlu_func__ int normalize(Word &m) {
  int e = int((m.hi & ~sign) >> 20);
  m.hi &= 0xfffffu;
  if (e) m.hi |= 0x100000u;
  else {
    e = 1;
    while (!(m.hi & 0x100000u)) {
      m = left(m, 1);
      --e;
    }
  }
  return e-1023;
}
// m has its leading bit at 55 and three low guard/round/sticky bits.
__mlu_func__ Word pack(Word m, int e, unsigned negative) {
  if (e > 1023) return {0, negative | inf};
  if (e < -1022) {
    m = right_jam(m, unsigned(-1022-e));
    e = -1022;
  }
  const unsigned increment = (m.lo & 4u) && (m.lo & 11u);
  const unsigned lo = ((m.lo >> 3) | (m.hi << 29)) + increment;
  const unsigned hi = (m.hi >> 3) + unsigned(increment && lo == 0);
  return {lo, negative | ((unsigned(e+1022) << 20) + hi)};
}
__mlu_func__ Word sum(Word x, Word y) {
  if (nan_bits(x) || nan_bits(y)) return nan_value();
  const unsigned a = x.hi & ~sign, b = y.hi & ~sign;
  if (a < b || (a == b && x.lo < y.lo)) {
    const Word t = x; x = y; y = t;
  }
  const unsigned negative = x.hi & sign;
  const bool sub = ((x.hi ^ y.hi) & sign) != 0;
  if ((x.hi & ~sign) == inf) return sub && a == b ? nan_value() : x;
  if (zero(y)) return sub && zero(x) ? Word{0, 0} : x;
  if (sub && a == b && x.lo == y.lo) return {0, 0};
  int e = normalize(x);
  const int other = normalize(y);
  x = left(x, 3);
  y = right_jam(left(y, 3), unsigned(e-other));
  if (sub) {
    x.hi -= y.hi + unsigned(x.lo < y.lo);
    x.lo -= y.lo;
    while (!(x.hi & 0x800000u)) {
      x = left(x, 1);
      --e;
    }
  } else {
    const unsigned lo = x.lo+y.lo;
    x.hi += y.hi + unsigned(lo < x.lo);
    x.lo = lo;
    if (x.hi & 0x1000000u) {
      x = right_jam(x, 1);
      ++e;
    }
  }
  return pack(x, e, negative);
}
__mlu_func__ Word product(Word x, Word y) {
  if (nan_bits(x) || nan_bits(y)) return nan_value();
  const unsigned negative = (x.hi ^ y.hi) & sign;
  if ((x.hi & ~sign) == inf || (y.hi & ~sign) == inf)
    return zero(x) || zero(y) ? nan_value() : Word{0, negative | inf};
  if (zero(x) || zero(y)) return {0, negative};
  int e = normalize(x) + normalize(y);
  const unsigned u[4] = {x.lo & 65535u, x.lo >> 16, x.hi & 65535u, x.hi >> 16};
  const unsigned v[4] = {y.lo & 65535u, y.lo >> 16, y.hi & 65535u, y.hi >> 16};
  unsigned w[8] = {};
  for (int i = 0; i < 4; ++i) {
    unsigned carry = 0;
    for (int j = 0; j < 4; ++j) {
      const unsigned total = u[i]*v[j] + carry + w[i+j];
      w[i+j] = total & 65535u;
      carry = total >> 16;
    }
    w[i+4] = carry;
  }
  Word m{w[3] | (w[4] << 16), w[5] | (w[6] << 16)};
  m.lo |= unsigned(bool(w[0] || w[1] || w[2]));
  const unsigned adjust = (w[6] >> 9);
  return pack(right_jam(m, 1+adjust), e+int(adjust), negative);
}
} // namespace bang_fp64
