#include "kernel_operator.h"

using namespace AscendC;

// Each shard writes only the rows it owns. The caller clears unowned rows.
extern "C" __global__ __aicore__ void qwen4_ple_gather_bf16(
    GM_ADDR ids, GM_ADDR shard, GM_ADDR out, int64_t pairs,
    int64_t start, int64_t count) {
  constexpr uint32_t tile = 256;
  constexpr uint32_t width = 128;
  TPipe pipe;
  TBuf<TPosition::VECCALC> indices, rows;
  pipe.InitBuffer(indices, tile * sizeof(int64_t));
  pipe.InitBuffer(rows, width * sizeof(uint16_t));
  auto ix = indices.Get<int64_t>();
  auto row = rows.Get<uint16_t>();
  GlobalTensor<int64_t> index;
  GlobalTensor<uint16_t> src, dst;
  index.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ids));
  src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(shard));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out));
  for (int64_t base = GetBlockIdx() * tile; base < pairs;
       base += GetBlockNum() * tile) {
    uint32_t len = pairs - base < tile ? pairs - base : tile;
    DataCopy(ix, index[base], len);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t j = 0; j < len; ++j) {
      int64_t local = ix.GetValue(j) - start;
      if (local < 0 || local >= count) continue;
      DataCopy(row, src[local * width], width);
      SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      DataCopy(dst[(base + j) * width], row, width);
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
  }
}
