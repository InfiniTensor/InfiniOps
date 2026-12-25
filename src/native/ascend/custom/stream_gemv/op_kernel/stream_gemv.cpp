#include "kernel_operator.h"
using namespace AscendC;

// Keep the GM->L1 engine busy across output tiles, including the epilogue.
// layout: 0 dense, 1 padded PA input, 2 split Q/K/PE output.
// Weights are packed [N/nt,K/kt,kt/16,nt/16,16,16].
template <int M>
__aicore__ inline void run_stream(GM_ADDR x, GM_ADDR weight, GM_ADDR out, int k,
                                  int n, int nt, int kt, int depth,
                                  int layout) {
  int block = GetBlockIdx(), blocks = GetBlockNum();
  int tiles = n / nt;
  int rows = (tiles + blocks - 1 - block) / blocks;
  if (rows <= 0) return;
  int chunks = k / kt, size = nt * kt, total = rows * chunks;
  int buffers = size <= 16384 ? 2 : 1;
  TPipe pipe;
  TBuf<TPosition::A2> a;
  TBuf<TPosition::B1> l;
  TBuf<TPosition::B2> w;
  TBuf<TPosition::CO1> c;
  TBuf<TPosition::VECCALC> f, h;
  pipe.InitBuffer(a, k * M * 2);
  pipe.InitBuffer(l, depth * size * 2);
  pipe.InitBuffer(w, buffers * size * 2);
  pipe.InitBuffer(c, nt * 16 * M * 4);
  pipe.InitBuffer(f, nt * 16 * M * 4);
  pipe.InitBuffer(h, nt * M * 2);
  auto av = a.Get<half>();
  auto l1 = l.Get<half>();
  auto l0 = w.Get<half>();
  auto acc = c.Get<float>();
  auto fy = f.Get<float>();
  auto hy = h.Get<half>();
  GlobalTensor<half> gx, gw, gy;
  gx.SetGlobalBuffer((__gm__ half*)x);
  gw.SetGlobalBuffer((__gm__ half*)weight);
  gy.SetGlobalBuffer((__gm__ half*)out);
  // Read only the 64 value channels of each 96-wide PA head.
  if (layout == 1) {
    TBuf<TPosition::A1> tmp;
    pipe.InitBuffer(tmp, M * 2560 * 2);
    auto compact = tmp.Get<half>();
    DataCopy(compact, gx, DataCopyParams(40 * M, 4, 2, 0));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData(av, compact, {0, (uint8_t)(M * k / 256), 1, 0, 0, false, 0});
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
  } else
    LoadData(av, gx, {0, (uint8_t)(M * k / 256), 1, 0, 0, false, 0});
  SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
  int next = 0, col = block;
  for (int j = 0; j < depth && j < total; j++) {
    DataCopy(l1[j * size], gw[col * nt * k + next * size], size);
    SetFlag<HardEvent::MTE2_MTE1>(j);
    if (++next == chunks) {
      next = 0;
      col += blocks;
    }
  }
  MmadParams mm;
  mm.m = 1;
  mm.n = nt;
  mm.k = kt;
  DataCopyEnhancedParams ep;
  ep.blockMode = BlockMode::BLOCK_MODE_VECTOR;
  WaitFlag<HardEvent::MTE2_M>(EVENT_ID2);
  int slot = 0, b = 0, i = 0;
  for (int y = block * nt; y < n; y += blocks * nt) {
    for (int t = 0; t < chunks; ++t, ++i) {
      WaitFlag<HardEvent::MTE2_MTE1>(slot);
      if (i >= buffers) WaitFlag<HardEvent::M_MTE1>(b);
      LoadData(l0[b * size], l1[slot * size],
               {0, (uint8_t)(size / 256), 1, 0, 0, false, 0});
      SetFlag<HardEvent::MTE1_M>(b);
      if (i + depth < total) {
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        DataCopy(l1[slot * size], gw[col * nt * k + next * size], size);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
        if (++next == chunks) {
          next = 0;
          col += blocks;
        }
      }
      WaitFlag<HardEvent::MTE1_M>(b);
      mm.isBias = t != 0;
      for (int m = 0; m < M; ++m)
        Mmad(acc[m * nt * 16], av[m * k + t * kt], l0[b * size], mm);
      PipeBarrier<PIPE_M>();
      if (i + buffers < total) SetFlag<HardEvent::M_MTE1>(b);
      if (++slot == depth) slot = 0;
      if (++b == buffers) b = 0;
    }
    SetFlag<HardEvent::M_V>(EVENT_ID2);
    WaitFlag<HardEvent::M_V>(EVENT_ID2);
    for (int m = 0; m < M; ++m)
      DataCopy(fy[m * nt], acc[m * nt * 16], {1, (uint16_t)(nt / 16), 0, 0},
               ep);
    PipeBarrier<PIPE_V>();
    Cast(hy, fy, RoundMode::CAST_NONE, nt * M);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    for (int m = 0; m < M; ++m) {
      int dst = y + m * n;
      if (M == 4 && layout == 2) {
        // Three contiguous projections, with no post-GEMV split copies.
        if (y < 768)
          dst = y + m * 768;
        else if (y < 1024)
          dst = M * 768 + y - 768 + m * 256;
        else
          dst = M * 1024 + y - 1024 + m * 32;
      }
      DataCopy(gy[dst], hy[m * nt], nt);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::V_M>(EVENT_ID2);
    WaitFlag<HardEvent::V_M>(EVENT_ID2);
  }
}
extern "C" __global__ __aicore__ void stream_gemv(
    GM_ADDR x, GM_ADDR weight, GM_ADDR out, int64_t k, int64_t n, int64_t nt,
    int64_t kt, int64_t depth, int64_t batch, int64_t layout) {
  if (batch == 1)
    run_stream<1>(x, weight, out, k, n, nt, kt, depth, layout);
  else
    run_stream<4>(x, weight, out, k, n, nt, kt, depth, layout);
}
