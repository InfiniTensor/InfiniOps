#include "kernel_operator.h"

namespace {
constexpr uint32_t kMaxWidth = 8 * (512 + 1);
using namespace AscendC;

// One vector core owns a complete group. The low three bits of each
// sort key identify a lane. A positive int32 length has at most 29 block bits.
class UnionRows {
 public:
  __aicore__ inline void Run(GM_ADDR compact, GM_ADDR lengths, GM_ADDR rows,
                             GM_ADDR indices, GM_ADDR counts, GM_ADDR mask,
                             int64_t n, int64_t groups, uint32_t k) {
    auto keys = reinterpret_cast<__gm__ int32_t*>(compact);
    auto visible = reinterpret_cast<__gm__ int32_t*>(lengths);
    auto mapping = reinterpret_cast<__gm__ int32_t*>(rows);
    GlobalTensor<int32_t> ids, sizes, bits;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    sizes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
    bits.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mask));
    const uint32_t width = (k + 1) * 8;
    pipe.InitBuffer(storage, (7 * kMaxWidth + 256 + 8) * sizeof(uint32_t));
    auto buf = storage.Get<uint32_t>();
    auto a = buf;
    auto b = buf[kMaxWidth];
    auto hist = buf[2 * kMaxWidth];
    auto out = buf[2 * kMaxWidth + 256].ReinterpretCast<int32_t>();
    auto masks = out[kMaxWidth];
    auto count = masks[4 * kMaxWidth];
    for (int64_t g = GetBlockIdx(); g < groups; g += GetBlockNum()) {
      uint32_t used = 0;
      uint32_t lens[8];
      for (uint32_t lane = 0; lane < 8; ++lane) {
        const int64_t row = mapping[g * 8 + lane];
        lens[lane] = 0;
        if (row < 0 || row >= n) continue;
        const int32_t len = visible[row];
        if (len <= 0) continue;
        lens[lane] = len;
        const uint32_t full = len / 4;
        for (uint32_t j = 0; j < k; ++j) {
          const uint32_t col = keys[row * (k + 3) + j];
          if (col < full) a.SetValue(used++, (col << 3) | lane);
        }
        if (len % 4) a.SetValue(used++, (full << 3) | lane);
      }
      for (uint32_t shift = 0; shift < 32; shift += 8) {
        for (uint32_t i = 0; i < 256; ++i) hist.SetValue(i, 0);
        for (uint32_t i = 0; i < used; ++i) {
          uint32_t d = (a.GetValue(i) >> shift) & 255;
          hist.SetValue(d, hist.GetValue(d) + 1);
        }
        uint32_t pos = 0;
        for (uint32_t i = 0; i < 256; ++i) {
          uint32_t freq = hist.GetValue(i);
          hist.SetValue(i, pos);
          pos += freq;
        }
        for (uint32_t i = 0; i < used; ++i) {
          uint32_t x = a.GetValue(i);
          uint32_t d = (x >> shift) & 255;
          uint32_t p = hist.GetValue(d);
          b.SetValue(p, x);
          hist.SetValue(d, p + 1);
        }
        auto tmp = a;
        a = b;
        b = tmp;
      }
      uint32_t size = 0;
      for (uint32_t i = 0; i < used;) {
        const uint32_t col = a.GetValue(i) >> 3;
        uint32_t m[4] = {0, 0, 0, 0};
        do {
          const uint32_t lane = a.GetValue(i++) & 7;
          for (uint32_t j = 0; j < 4; ++j)
            if (4 * col + j < lens[lane]) m[j] |= 1u << lane;
        } while (i < used && (a.GetValue(i) >> 3) == col);
        out.SetValue(size, col);
        for (uint32_t j = 0; j < 4; ++j) masks.SetValue(size * 4 + j, m[j]);
        ++size;
      }
      count.SetValue(0, size);
      for (uint32_t i = size; i < width; ++i) out.SetValue(i, -1);
      for (uint32_t i = 4 * size; i < 4 * width; ++i) masks.SetValue(i, 0);
      SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
      DataCopy(ids[g * width], out, width);
      DataCopy(bits[g * 4 * width], masks, 4 * width);
      DataCopyExtParams single{1, 4, 0, 0, 0};
      DataCopyPad(sizes[g], count, single);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
  }

 private:
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
};
}  // namespace

extern "C" __global__ __aicore__ void qsa_union_inputs(
    GM_ADDR compact, GM_ADDR lengths, GM_ADDR rows, GM_ADDR indices,
    GM_ADDR counts, GM_ADDR mask, int64_t n, int64_t groups, uint32_t k) {
  UnionRows op;
  op.Run(compact, lengths, rows, indices, counts, mask, n, groups, k);
}
