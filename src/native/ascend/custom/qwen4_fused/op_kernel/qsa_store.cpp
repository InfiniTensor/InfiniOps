#include "kernel_operator.h"

namespace {
__aicore__ inline int64_t Read(GM_ADDR addr, int64_t i, int32_t bytes) {
  return bytes == 8 ? reinterpret_cast<__gm__ int64_t*>(addr)[i]
                    : reinterpret_cast<__gm__ int32_t*>(addr)[i];
}

__aicore__ inline void Write(GM_ADDR addr, int64_t i, int32_t bytes, int64_t x) {
  if (bytes == 8) {
    reinterpret_cast<__gm__ int64_t*>(addr)[i] = x;
  } else {
    reinterpret_cast<__gm__ int32_t*>(addr)[i] = static_cast<int32_t>(x);
  }
}
}  // namespace
extern "C" __global__ __aicore__ void qsa_store_key_position_rows(
    GM_ADDR keys, GM_ADDR positions, GM_ADDR slots, GM_ADDR k, GM_ADDR p,
    GM_ADDR map, int64_t n, int64_t sources, int64_t capacity, int64_t width,
    int64_t kr, int64_t kc, int64_t pr, int64_t pc, int64_t ss, int64_t ms,
    int32_t pw, int32_t sw, int32_t iw, int32_t mw) {
  auto dst = reinterpret_cast<__gm__ uint16_t*>(keys);
  auto src = reinterpret_cast<__gm__ uint16_t*>(k);
  // Adjacent position triples can share a cache line.
  for (int64_t i = 0; i < n; ++i) {
    const int64_t slot = Read(slots, i * ss, iw);
    const int64_t row = mw ? Read(map, i * ms, mw) : i;
    if (slot < 0 || slot >= capacity || row < 0 || row >= sources) continue;
    for (int64_t j = 0; j < width; ++j)
      dst[slot * width + j] = src[row * kr + j * kc];
    for (int64_t j = 0; j < 3; ++j)
      Write(positions, slot * 3 + j, pw, Read(p, row * pr + j * pc, sw));
  }
}
