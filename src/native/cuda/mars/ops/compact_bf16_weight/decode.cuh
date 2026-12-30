#pragma once
namespace infini::ops::compact_bf16 {
using Vec = int __attribute__((ext_vector_type(4)));
// One lane restores four vectors of eight BF16 weights, one vector
// per quarter of K. Every group of 64 lanes reads three aligned
// 16-byte stripes plus a word containing four base exponents.
__device__ inline int payload_index(int p) { return (p / 64) * 192 + p % 64; }
__device__ inline void decode(const Vec* data, int count, int p, Vec* z) {
  const int i = payload_index(p);
  auto x = data[i], y = data[i + 64], w = data[i + 128];
  const auto* meta = reinterpret_cast<const unsigned*>(data + 3 * count / 4);
  unsigned tag = meta[p];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned f = x[j], g = y[j], h = w[j];
    unsigned d = ((f >> 11) & 0x000f000f) | ((g >> 7) & 0x00f000f0) |
                 ((h >> 3) & 0x07000700) | ((h << 1) & 0x80008000);
    z[0][j] = (f & 0x87ff87ff) + (tag & 255) * 0x800080u;
    z[1][j] = (g & 0x87ff87ff) + ((tag >> 8) & 255) * 0x800080u;
    z[2][j] = (h & 0x87ff87ff) + ((tag >> 16) & 255) * 0x800080u;
    z[3][j] = d + (tag >> 24) * 0x800080u;
  }
  // A high bit selects a complete, unmodified 16-byte exception.
  if (tag & 0x80808080u) {
    auto* raw = reinterpret_cast<const Vec*>(meta + count / 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned byte = (tag >> (8 * j)) & 255;
      if (byte >= 128) z[j] = raw[(p >> 9) * 128 + byte - 128];
    }
  }
}
}  // namespace infini::ops::compact_bf16
