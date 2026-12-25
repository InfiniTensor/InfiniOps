#pragma once
#include "real.h"

#ifdef INFINIOPS_BANG_DEVICE
namespace bang_fp64 {
// exp(x) for x <= 0. Reduce x = n*log(2) + r, using a split constant
// so that n*log(2)_hi is exact. Round only after scaling by 2^n.
__mlu_func__ Word exp_negative(Word x) {
  if (nan_bits(x)) return nan_value();
  if (greater({0, 0xc0875000u}, x)) return {};
  const int n = int(narrow(x) * 1.44269504f - 0.5f);
  const auto m = widen(float(-n));
  auto r = sum(x, product(m, {0xfee00000u, 0x3fe62e42u}));
  r = sum(r, product(m, {0x35793c76u, 0x3dea39efu}));
  auto p = one();
  for (int i = 16; i >= 1; --i)
    p = sum(one(), divide(product(p, r), widen(float(i))));
  const int e = normalize(p);
  return pack(left(p, 3), n + e, 0);
}
__mlu_func__ Word logistic(Word x) {
  const bool negative = x.hi & sign;
  x.hi |= sign;
  const auto y = exp_negative(x);
  return divide(negative ? y : one(), sum(one(), y));
}
__mlu_func__ Word gelu(Word x, bool approximate) {
  if (nan_bits(x)) return nan_value();
  if ((x.hi & ~sign) >= 0x40440000u) return x.hi & sign ? Word{0, sign} : x;
  const auto square = product(x, x);
  if (approximate) {
    // tanh(t) = 2*sigmoid(2*t)-1.
    const auto cubic = product({0x6d4801f7u, 0x3fa6e4e2u}, product(x, square));
    const auto z = product({0x33d43651u, 0x3ff98845u}, sum(x, cubic));
    return product(x, logistic(z));
  }
  const Word half_value{0, 0x3fe00000u};
  const auto density = product({0x33d43651u, 0x3fd98845u}, exp_negative(product(negate(half_value), square)));
  const Word magnitude{x.lo, x.hi & ~sign};
  Word tail{};
  if (magnitude.hi < 0x40000000u) {
    // Integrate around zero using the non-alternating normal CDF series.
    auto p = one();
    for (int i = 25; i > 0; --i)
      p = sum(one(), divide(product(square, p), widen(float(2*i+1))));
    tail = sum(half_value, negate(product(product(magnitude, density), p)));
  } else {
    // Mills ratio via Laplace's continued fraction, avoiding cancellation.
    auto p = magnitude;
    for (int i = 112; i > 0; --i)
      p = sum(magnitude, divide(widen(float(i)), p));
    tail = divide(density, p);
  }
  return product(x, x.hi & sign ? tail : sum(one(), negate(tail)));
}
} // namespace bang_fp64
#endif
