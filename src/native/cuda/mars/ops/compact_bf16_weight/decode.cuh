#pragma once
namespace infini::ops::compact_bf16 {
using Vec = int __attribute__((ext_vector_type(4)));
using Pair = int __attribute__((ext_vector_type(2)));
// Eight BF16 values share a base exponent. The last two 12-bit values
// occupy the spare nibbles of the first six. A base with bit 7 set
// indexes an exact 16-byte copy within this group of 2048 vectors.
__device__ inline Vec decode(const Vec* data, int count, int i) {
  const auto* lo = reinterpret_cast<const Pair*>(data);
  const auto* hi = reinterpret_cast<const unsigned*>(lo + count);
  const auto* meta = reinterpret_cast<const unsigned char*>(hi + count);
  const auto* raw = reinterpret_cast<const Vec*>(meta + count);
  Pair parts = lo[i];
  unsigned a = parts.x, b = parts.y, c = hi[i];
  unsigned d = ((a >> 11) & 0x000f000f) | ((b >> 7) & 0x00f000f0) |
               ((c >> 3) & 0x07000700) | ((c << 1) & 0x80008000);
  unsigned base = meta[i];
  unsigned offset = base * 0x00800080;
  Vec z;
  z.x = (a & 0x87ff87ff) + offset;
  z.y = (b & 0x87ff87ff) + offset;
  z.z = (c & 0x87ff87ff) + offset;
  z.w = d + offset;
  if (base >= 128) z = raw[(i >> 11) * 128 + base - 128];
  return z;
}
}  // namespace infini::ops::compact_bf16
