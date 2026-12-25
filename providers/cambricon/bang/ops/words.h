#pragma once
#include "numeric.h"
#include <cstring>

namespace bang_fp64 {
struct Bits { unsigned lo, hi; };
}
#ifdef INFINIOPS_BANG_DEVICE
#include "binary64.h"
namespace bang_fp64 {
// Integral products are computed modulo the storage width. Matching signed
// and unsigned operations have the same low bits on the contract's domain.
__mlu_func__ Word read(const BangArray &a, int i) {
  const int j = physical(a, i);
  if (a.type == kBangI8 || a.type == kBangU8 || a.type == kBangBYTE)
    return {static_cast<const unsigned char *>(a.data)[j], 0};
  if (a.type == kBangI16 || a.type == kBangU16)
    return {static_cast<const unsigned short *>(a.data)[j], 0};
  const auto *p = static_cast<const unsigned *>(a.data);
  if (a.type == kBangI32 || a.type == kBangU32) return {p[j], 0};
  return {p[2*j], p[2*j+1]};
}
__mlu_func__ void write(const BangArray &a, int i, Word x) {
  const int j = physical(a, i);
  if (a.type == kBangI8 || a.type == kBangU8 || a.type == kBangBYTE)
    static_cast<unsigned char *>(a.data)[j] = x.lo;
  else if (a.type == kBangI16 || a.type == kBangU16)
    static_cast<unsigned short *>(a.data)[j] = x.lo;
  else if (a.type == kBangI32 || a.type == kBangU32)
    static_cast<unsigned *>(a.data)[j] = x.lo;
  else {
    auto *p = static_cast<unsigned *>(a.data) + 2*j;
    p[0] = x.lo;
    p[1] = x.hi;
  }
}
__mlu_func__ Word add_bits(Word x, Word y) {
  const unsigned lo = x.lo + y.lo;
  return {lo, x.hi + y.hi + unsigned(lo < x.lo)};
}
__mlu_func__ Word mul_bits(Word x, Word y) {
  const unsigned l = x.lo & 65535u, h = x.lo >> 16;
  const unsigned v = y.lo & 65535u, w = y.lo >> 16;
  const unsigned mid = h*v + ((l*v) >> 16);
  const unsigned carry = (mid >> 16) + (((mid & 65535u) + l*w) >> 16);
  return {x.lo*y.lo, h*w + carry + x.lo*y.hi + y.lo*x.hi};
}
__mlu_func__ Word truncate_float(float x) {
  union { float f; unsigned u; } value;
  value.f = x;
  const int e = int((value.u >> 23) & 255u) - 127;
  if (e < 0 || e > 63) return {};
  const unsigned m = (value.u & 0x7fffffu) | 0x800000u;
  const Word n = e <= 23 ? Word{m >> (23-e), 0} :
                 e < 55 ? left({m, 0}, e-23) : Word{0, m << (e-55)};
  return value.u & sign ? add_bits({~n.lo, ~n.hi}, {1, 0}) : n;
}
} // namespace bang_fp64
#else
namespace {
template<class T> inline bang_fp64::Bits bits_of(T x) {
  static_assert(sizeof(T) == sizeof(bang_fp64::Bits));
  bang_fp64::Bits bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}
} // namespace
#endif
