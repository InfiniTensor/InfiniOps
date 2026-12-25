#pragma once
#include "inference.h"

struct BangCounter { unsigned seed_lo, seed_hi, offset_lo, offset_hi; };

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Philox2x32 with a per-element counter. Split the multiply into 16-bit
// limbs to compute the high word without an MLU int64 instruction.
__mlu_func__ float sample(BangCounter c, unsigned i) {
  unsigned lo = c.offset_lo + i;
  unsigned hi = (c.offset_hi + unsigned(lo < i)) ^ c.seed_hi;
  unsigned key = c.seed_lo;
  for (int j = 0; j < 10; ++j) {
    const unsigned l = lo & 65535u, h = lo >> 16;
    const unsigned b = 0xd256u, a = 0xd193u;
    const unsigned mid = h*a + ((l*a) >> 16);
    const unsigned high = h*b + (mid >> 16) + (((mid & 65535u) + l*b) >> 16);
    const unsigned next = high ^ key ^ hi;
    hi = lo*0xd256d193u;
    lo = next;
    key += 0x9e3779b9u;
  }
  return float(lo >> 8) * (1.f / 16777216.f);
}
} // namespace
#else
namespace {
inline BangCounter counter(std::uint64_t seed, std::uint64_t offset) {
  return {unsigned(seed), unsigned(seed >> 32), unsigned(offset), unsigned(offset >> 32)};
}
} // namespace
#endif
