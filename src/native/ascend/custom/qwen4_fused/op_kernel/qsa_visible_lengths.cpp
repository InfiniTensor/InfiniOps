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

extern "C" __global__ __aicore__ void prepare_qsa_visible_lengths(
    GM_ADDR positions, GM_ADDR lengths, GM_ADDR mapping, GM_ADDR out,
    int64_t rows, int64_t n, int64_t ps, int64_t ls, int64_t ms,
    int32_t pw, int32_t lw, int32_t mw, int32_t ow) {
  for (int64_t base = AscendC::GetBlockIdx() * 128; base < rows;
       base += AscendC::GetBlockNum() * 128) {
    for (int64_t i = base; i < base + 128 && i < rows; ++i) {
      int64_t req = Read(mapping, i * ms, mw);
      if (req < 0) req += n;
      const int64_t len = req >= 0 && req < n ? Read(lengths, req * ls, lw) : 0;
      const int64_t pos = Read(positions, i * ps, pw);
      Write(out, i, ow, pos < 0 ? 0 : (pos >= len ? len : pos + 1));
    }
  }
}
