#pragma once
#include "words.h"

#ifdef INFINIOPS_BANG_DEVICE
namespace bang_fp64 {
__mlu_func__ Word scalar(Bits x) { return {x.lo, x.hi}; }
__mlu_func__ Word one() { return {0, 0x3ff00000u}; }
__mlu_func__ Word negate(Word x) { return {x.lo, x.hi ^ sign}; }
__mlu_func__ bool greater(Word x, Word y) {
  if (nan_bits(x) || nan_bits(y) || (zero(x) && zero(y))) return false;
  if ((x.hi ^ y.hi) & sign) return !(x.hi & sign);
  if (x.hi & sign) return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo);
  return x.hi > y.hi || (x.hi == y.hi && x.lo > y.lo);
}
// Convert when a contract explicitly calls for FP32 accumulation.
__mlu_func__ Word widen(float x) {
  union { unsigned u; float f; } value;
  value.f = x;
  const unsigned negative = value.u & sign;
  unsigned m = value.u & 0x7fffffu;
  int e = int((value.u >> 23) & 255u);
  if (e == 255) return m ? nan_value() : Word{0, negative | inf};
  if (!e) {
    if (!m) return {0, negative};
    e = 1;
    while (!(m & 0x800000u)) { m <<= 1; --e; }
    m &= 0x7fffffu;
  }
  return {m << 29, negative | (unsigned(e+896) << 20) | (m >> 3)};
}
__mlu_func__ float narrow(Word x) {
  union { unsigned u; float f; } value;
  const unsigned negative = x.hi & sign;
  if (zero(x)) value.u = negative;
  else if ((x.hi & ~sign) >= inf) value.u = negative | (nan_bits(x) ? 0x7fc00000u : 0x7f800000u);
  else {
    int e = normalize(x);
    if (e > 127) value.u = negative | 0x7f800000u;
    else {
      if (e < -126) { x = right_jam(x, unsigned(-126-e)); e = -126; }
      const unsigned a = right_jam(x, 26).lo;
      const unsigned m = (a >> 3) + unsigned((a & 4u) && (a & 11u));
      value.u = negative | ((unsigned(e+126) << 23) + m);
    }
  }
  return value.f;
}
__mlu_func__ Word divide(Word x, Word y) {
  const unsigned negative = (x.hi ^ y.hi) & sign;
  const bool a = (x.hi & ~sign) == inf, b = (y.hi & ~sign) == inf;
  if (nan_bits(x) || nan_bits(y) || (a && b) || (zero(x) && zero(y))) return nan_value();
  if (a || zero(y)) return {0, negative | inf};
  if (b || zero(x)) return {0, negative};
  int e = normalize(x) - normalize(y);
  if (x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo)) {
    x = left(x, 1);
    --e;
  }
  Word q{};
  for (int i = 0; i < 56; ++i) {
    q = left(q, 1);
    if (x.hi > y.hi || (x.hi == y.hi && x.lo >= y.lo)) {
      x.hi -= y.hi + unsigned(x.lo < y.lo);
      x.lo -= y.lo;
      ++q.lo;
    }
    x = left(x, 1);
  }
  q.lo |= unsigned(bool(x.hi || x.lo));
  return pack(q, e, negative);
}
__mlu_func__ Word root(Word x) {
  if (zero(x)) return {};
  if (x.hi & sign) return nan_value();
  if (x.hi >= inf) return x;
  const int e = normalize(x);
  const int odd = e & 1;
  x.hi += unsigned(1022+odd) << 20;
  Word r = widen(sqrtf(narrow(x)));
  for (int i = 0; i < 3; ++i)
    r = product({0, 0x3fe00000u}, sum(r, divide(x, r)));
  r.hi += unsigned((e-odd)/2) << 20;
  return r;
}
} // namespace bang_fp64
#endif
