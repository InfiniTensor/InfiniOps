#include "kernel_operator.h"

// FP16 M=4 GEMV, persistent packed weights, FP32 accumulation.
// Two L1 and two L0B slots allow MTE2/MTE1 to work ahead of Cube.
extern "C" __global__ __aicore__ void gemv4(GM_ADDR x, GM_ADDR weight,
                                            GM_ADDR output, int64_t k,
                                            int64_t n, int64_t nt, int64_t kt,
                                            int64_t pipeline) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::A2> abuf;
  AscendC::TBuf<AscendC::TPosition::B1> l1buf;
  AscendC::TBuf<AscendC::TPosition::B2> l0buf;
  AscendC::TBuf<AscendC::TPosition::CO1> cbuf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fbuf, hbuf;
  const int slots = pipeline ? 2 : 1;
  pipe.InitBuffer(abuf, k * 8);
  pipe.InitBuffer(l1buf, slots * nt * kt * 2);
  pipe.InitBuffer(l0buf, slots * nt * kt * 2);
  pipe.InitBuffer(cbuf, nt * 16 * 4 * 4);
  pipe.InitBuffer(fbuf, nt * 16 * 4 * 4);
  pipe.InitBuffer(hbuf, nt * 8);
  auto av = abuf.Get<half>();
  auto l1 = l1buf.Get<half>();
  auto l0 = l0buf.Get<half>();
  auto c = cbuf.Get<float>();
  auto fy = fbuf.Get<float>();
  auto hy = hbuf.Get<half>();
  AscendC::GlobalTensor<half> gx, gw, gy;
  gx.SetGlobalBuffer((__gm__ half*)x);
  gw.SetGlobalBuffer((__gm__ half*)weight);
  gy.SetGlobalBuffer((__gm__ half*)output);
  AscendC::LoadData(av, gx, {0, (uint8_t)(k / 64), 1, 0, 0, false, 0});
  AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
  AscendC::MmadParams mm;
  mm.m = 1;
  mm.n = nt;
  mm.k = kt;
  AscendC::DataCopyEnhancedParams ep;
  ep.blockMode = AscendC::BlockMode::BLOCK_MODE_VECTOR;
  const int chunks = k / kt;
  for (int64_t row = AscendC::GetBlockIdx() * nt; row < n;
       row += AscendC::GetBlockNum() * nt) {
    if (pipeline) {
      for (int t = 0; t < 2 && t < chunks; t++) {
        AscendC::DataCopy(l1[t * nt * kt], gw[row * k + t * nt * kt], nt * kt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(t);
      }
      for (int t = 0; t < chunks; t++) {
        const int slot = t & 1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
        if (t >= 2) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        AscendC::LoadData(l0[slot * nt * kt], l1[slot * nt * kt],
                          {0, (uint8_t)(nt * kt / 256), 1, 0, 0, false, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
        mm.isBias = t != 0;
        for (int m = 0; m < 4; ++m)
          AscendC::Mmad(c[m * nt * 16], av[m * k + t * kt], l0[slot * nt * kt],
                        mm);
        // Small M*N requires a Cube barrier before reusing the same
        // accumulator. M_MTE1 protects L0B, not this L0C dependency.
        // AscendC's MmadCompute adds PIPE_M when (M/16)*(N/16)<10.
        AscendC::PipeBarrier<PIPE_M>();
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        if (t + 2 < chunks) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
          AscendC::DataCopy(l1[slot * nt * kt], gw[row * k + (t + 2) * nt * kt],
                            nt * kt);
          AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
        }
      }
      for (int slot = 0; slot < 2 && slot < chunks; slot++) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID2);
    for (int m = 0; m < 4; ++m)
      AscendC::DataCopy(fy[m * nt], c[m * nt * 16],
                        {1, (uint16_t)(nt / 16), 0, 0}, ep);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(hy, fy, AscendC::RoundMode::CAST_NONE, nt * 4);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    for (int m = 0; m < 4; ++m)
      AscendC::DataCopy(gy[row + m * n], hy[m * nt], nt);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID2);
  }
}
