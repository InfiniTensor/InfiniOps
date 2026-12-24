#include "kernel_operator.h"

using namespace AscendC;

// Modes 0, 1, 2 gather history, scatter history and publish output.
// Skip the whole request when either slot is invalid, as on CUDA.
extern "C" __global__ __aicore__ void ple_copy_rows(
    GM_ADDR src, GM_ADDR dst, GM_ADDR initial, GM_ADDR final,
    int64_t batch, int64_t pool, int64_t bytes, int32_t wide, int32_t mode) {
  constexpr int64_t tile = 2048;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, tile);
  auto buf = storage.Get<uint8_t>();
  GlobalTensor<uint8_t> x, y;
  x.SetGlobalBuffer(src);
  y.SetGlobalBuffer(dst);
  const int64_t tiles = (bytes + tile - 1) / tile;
  for (int64_t i = GetBlockIdx(); i < batch * tiles; i += GetBlockNum()) {
    const int64_t b = i / tiles;
    const int64_t r = wide ? reinterpret_cast<__gm__ int64_t*>(initial)[b]
                           : reinterpret_cast<__gm__ int32_t*>(initial)[b];
    const int64_t w = wide ? reinterpret_cast<__gm__ int64_t*>(final)[b]
                           : reinterpret_cast<__gm__ int32_t*>(final)[b];
    if (r < 0 || r >= pool || w < 0 || w >= pool) continue;
    const int64_t offset = (i % tiles) * tile;
    const uint32_t len = bytes - offset < tile ? bytes - offset : tile;
    DataCopyExtParams params{1, len, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad(buf, x[(mode == 0 ? r : b) * bytes + offset], params, pad);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(y[(mode == 1 ? w : b) * bytes + offset], buf, params);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
}
