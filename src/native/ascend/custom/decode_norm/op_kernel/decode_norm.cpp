#include "kernel_operator.h"
using namespace AscendC;

// Split the joint projection while normalizing Q and latent K at once.
// mode=1: residual addition + rms, one row per core.
extern "C" __global__ __aicore__ void decode_norm(GM_ADDR x, GM_ADDR w,
                                                  GM_ADDR other, GM_ADDR y,
                                                  GM_ADDR second, int64_t batch,
                                                  int64_t mode) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> hb, fb;
  pipe.InitBuffer(hb, 16384);
  pipe.InitBuffer(fb, 49152);
  auto h = hb.Get<half>();
  auto f = fb.Get<float>();
  GlobalTensor<half> gx, gw, go, gy, gs;
  gx.SetGlobalBuffer((__gm__ half*)x);
  gw.SetGlobalBuffer((__gm__ half*)w);
  go.SetGlobalBuffer((__gm__ half*)other);
  gy.SetGlobalBuffer((__gm__ half*)y);
  gs.SetGlobalBuffer((__gm__ half*)second);
  for (int j = GetBlockIdx(); j < (mode ? batch : 2 * batch);
       j += GetBlockNum()) {
    int k = mode ? 2560 : (j % 2 ? 256 : 768);
    int row = mode ? j : j / 2;
    int offset = mode ? row * 2560 : row * 1056 + (j % 2 ? 768 : 0);
    DataCopy(h, gx[offset], k);
    if (!mode && j % 2)
      DataCopy(h[2560], go, k);
    else
      DataCopy(h[2560], gw, k);
    if (mode) DataCopy(h[5120], go[offset], k);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (mode) {
      Add(h[5120], h, h[5120], k);
      PipeBarrier<PIPE_V>();
      Cast(f, h[5120], RoundMode::CAST_NONE, k);
    } else
      Cast(f, h, RoundMode::CAST_NONE, k);
    Cast(f[2560], h[2560], RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Mul(f[5120], f, f, k);
    PipeBarrier<PIPE_V>();
    ReduceSum(f[11264], f[5120], f[7680], k);
    PipeBarrier<PIPE_V>();
    Muls(f[11264], f[11264], 1.f / k, 8);
    PipeBarrier<PIPE_V>();
    Adds(f[11264], f[11264], mode ? 1.e-5f : 1.e-6f, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(f[11264], f[11264], 8);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    float inv = 1.f / f.GetValue(11264);
    Muls(f, f, inv, k);
    PipeBarrier<PIPE_V>();
    // Match the FP16 intermediate in add_rms_norm.
    if (mode) {
      Cast(h, f, RoundMode::CAST_NONE, k);
      PipeBarrier<PIPE_V>();
      Mul(h, h, h[2560], k);
    } else {
      Mul(f, f, f[2560], k);
      PipeBarrier<PIPE_V>();
      Cast(h, f, RoundMode::CAST_NONE, k);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (mode || j % 2 == 0)
      DataCopy(gy[row * k], h, k);
    else
      DataCopy(gs[row * k], h, k);
    if (mode) DataCopy(gs[offset], h[5120], k);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
  }
}
