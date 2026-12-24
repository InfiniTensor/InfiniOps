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

extern "C" __global__ __aicore__ void prepare_qsa_lengths(
    GM_ADDR lengths, GM_ADDR starts, GM_ADDR complete, GM_ADDR residual,
    GM_ADDR cu, int64_t n, int64_t rows, int64_t ratio,
    int32_t ls, int32_t ss, int32_t cs, int32_t rs, int32_t qs) {
  for (int64_t i = 0; i <= n; ++i) {
    const int64_t start = Read(starts, i, ss);
    Write(cu, i, qs, start < rows ? start : rows);
    if (i < n) {
      const int64_t length = Read(lengths, i, ls);
      Write(complete, i, cs, length / ratio);
      Write(residual, i, rs, length % ratio);
    }
  }
}
