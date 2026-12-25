#include "kernel_operator.h"
using namespace AscendC;

// Five adjacent heads share one row of phase data and one K rotation.
// Negative PE row stride selects the compressed [B,256,288] layout.
extern "C" __global__ __aicore__ void fused_mla(
    GM_ADDR q, GM_ADDR kv, GM_ADDR pe, GM_ADDR phase, GM_ADDR slots, GM_ADDR qo,
    GM_ADDR kc, GM_ADDR vc, GM_ADDR errors, int64_t batch, int64_t stride) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> hb, fb;
  pipe.InitBuffer(hb, 3328);
  pipe.InitBuffer(fb, 5120);
  auto h = hb.Get<half>();
  auto f = fb.Get<float>();
  GlobalTensor<half> query, pair, rope, out, keys, values;
  GlobalTensor<float> table;
  GlobalTensor<int32_t> loc;
  query.SetGlobalBuffer((__gm__ half*)q);
  pair.SetGlobalBuffer((__gm__ half*)kv);
  rope.SetGlobalBuffer((__gm__ half*)pe);
  table.SetGlobalBuffer((__gm__ float*)phase);
  loc.SetGlobalBuffer((__gm__ int32_t*)slots);
  out.SetGlobalBuffer((__gm__ half*)qo);
  keys.SetGlobalBuffer((__gm__ half*)kc);
  values.SetGlobalBuffer((__gm__ half*)vc);
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(loc);
  const bool compressed = stride < 0;
  if (compressed) stride = -stride;
  const BinaryRepeatParams broadcast(1, 1, 1, 4, 4, 0);
  const BinaryRepeatParams combine(1, 1, 1, 4, 4, 4);
  const DataCopyParams scatter(30, 1, 0, 127);
  if (!compressed) {
    Duplicate<half>(h[1152], (half)0, 480);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
  }
  for (int group = GetBlockIdx(); group < batch * 8; group += GetBlockNum()) {
    int b = group / 8, j = group * 5, slot = loc.GetValue(b);
    // The compressed index is row-relative. Paged indices are absolute,
    // with three 128-token pages reserved for each request.
    const int first = compressed ? 0 : b * 384;
    if (slot < first || slot >= first + (compressed ? 256 : 384)) {
      // One aligned error record per core, sticky until the graph is checked.
      GlobalTensor<int32_t> flags;
      flags.SetGlobalBuffer((__gm__ int32_t*)errors);
      auto bad = fb.Get<int32_t>();
      Duplicate<int32_t>(bad, 1, 8);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
      DataCopy(flags[GetBlockIdx() * 8], bad, 8);
      PipeBarrier<PIPE_ALL>();
      continue;
    }
    DataCopy(h, query[j * 96 + 64], DataCopyParams(5, 2, 4, 0));
    DataCopy(h[160], rope[b * stride], 32);
    DataCopy(f[192], table[b * 32], 32);
    if (compressed) {
      if (group % 8 == 0) DataCopy(h[672], pair[b * 256], 256);
    } else {
      DataCopy(h[192], query[j * 96], 480);
      DataCopy(h[672], pair[j * 128], DataCopyParams(5, 4, 4, 2));
      DataCopy(h[1152], pair[j * 128 + 64], DataCopyParams(5, 4, 4, 2));
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(f, h, RoundMode::CAST_NONE, 192);
    PipeBarrier<PIPE_V>();
    Mul(f[224], f, f[192], 16, 6, broadcast);
    Mul(f[416], f[16], f[208], 16, 6, broadcast);
    Mul(f[608], f[16], f[192], 16, 6, broadcast);
    Mul(f[800], f, f[208], 16, 6, broadcast);
    PipeBarrier<PIPE_V>();
    Sub(f[992], f[224], f[416], 16, 6, combine);
    Add(f[1008], f[608], f[800], 16, 6, combine);
    PipeBarrier<PIPE_V>();
    Cast(h, f[992], RoundMode::CAST_NONE, 192);
    PipeBarrier<PIPE_V>();
    if (!compressed) {
      Adds(h[256], h, (half)0, 32, 5, UnaryRepeatParams(1, 1, 6, 2));
      Adds(h[736], h[160], (half)0, 32, 5, UnaryRepeatParams(1, 1, 6, 0));
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (compressed) {
      DataCopy(out[j * 32], h, 160);
      if (group % 8 == 0) {
        const int dst = (b * 256 + slot) * 288;
        DataCopy(keys[dst], h[672], 256);
        DataCopy(keys[dst + 256], h[160], 32);
      }
    } else {
      const int dst =
          ((slot / 128) * 240 + (j % 40) * 6) * 2048 + (slot % 128) * 16;
      DataCopy(out[j * 96], h[192], 480);
      DataCopy(keys[dst], h[672], scatter);
      DataCopy(values[dst], h[1152], scatter);
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
}
