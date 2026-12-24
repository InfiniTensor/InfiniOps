#include "kernel_operator.h"

namespace {
__aicore__ inline int64_t Read(GM_ADDR addr, int64_t i, int32_t bytes) {
  return bytes == 8 ? reinterpret_cast<__gm__ int64_t*>(addr)[i]
                    : reinterpret_cast<__gm__ int32_t*>(addr)[i];
}
}  // namespace

extern "C" __global__ __aicore__ void pack_qsa_group_indices_npu(
    GM_ADDR ids, GM_ADDR positions, GM_ADDR lengths, GM_ADDR mapping, GM_ADDR out,
    GM_ADDR keys, GM_ADDR values, GM_ADDR kc, GM_ADDR vc, GM_ADDR slots, GM_ADDR sources,
    int64_t rows, int64_t reqs, int64_t ratio, int64_t groups, int64_t rs, int64_t cs,
    int32_t pw, int32_t lw, int32_t mw, int64_t stores, int64_t nsrc, int64_t capacity,
    int64_t width, int64_t ks, int64_t vs, int32_t sw, int32_t rw) {
  const int64_t total = rows > stores ? rows : stores;
  auto src = reinterpret_cast<__gm__ int32_t*>(ids);
  auto dst = reinterpret_cast<__gm__ int32_t*>(out);
  const int64_t cols = groups + ratio - 1;
  for (int64_t base = AscendC::GetBlockIdx() * 16; base < total;
       base += AscendC::GetBlockNum() * 16) {
    for (int64_t r = base; r < base + 16 && r < total; ++r) {
      if (r < rows) {
        const int64_t req = Read(mapping, r, mw);
        const int64_t len = req >= 0 && req < reqs ? Read(lengths, req, lw) : 0;
        const int64_t pos = Read(positions, r, pw);
        const int64_t visible = pos < 0 ? 0 : pos + 1;
        const int64_t full = (visible < len ? visible : len) / ratio;
        const int64_t tail = (visible / ratio) * ratio;
        for (int64_t i = 0; i < groups; ++i)
          dst[r * cols + i] = i < full ? src[r * rs + i * cs] : -1;
        for (int64_t i = 0; i < ratio - 1; ++i)
          dst[r * cols + groups + i] = tail + i < visible && tail + i < len ? tail + i : -1;
      }
      if (r >= stores) continue;
      const int64_t slot = Read(slots, r, sw);
      const int64_t source = rw ? Read(sources, r, rw) : r;
      if (slot < 0 || slot >= capacity || source < 0 || source >= nsrc) continue;
      for (int64_t i = 0; i < width; ++i) {
        reinterpret_cast<__gm__ uint16_t*>(kc)[slot * width + i] =
            reinterpret_cast<__gm__ uint16_t*>(keys)[source * ks + i];
        reinterpret_cast<__gm__ uint16_t*>(vc)[slot * width + i] =
            reinterpret_cast<__gm__ uint16_t*>(values)[source * vs + i];
      }
    }
  }
}
