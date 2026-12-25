#include "kernel_operator.h"

using namespace AscendC;

namespace {
// Each vector core owns 16 independent heads and all their time steps.
// This makes both parameter gradients local FP32 reductions.
__aicore__ inline void reduce_time(LocalTensor<float> values, unsigned rows) {
  while (rows > 1) {
    unsigned half_rows = (rows + 1) / 2;
    Add(values, values, values[half_rows * 16], (rows / 2) * 16);
    PipeBarrier<PIPE_V>();
    rows = half_rows;
  }
}
} // namespace

extern "C" __global__ __aicore__ void infiniops_npu_decay(
    GM_ADDR a, GM_ADDR b, GM_ADDR alog, GM_ADDR bias, GM_ADDR dg, GM_ADDR db,
    GM_ADDR y, GM_ADDR p, GM_ADDR dlog, GM_ADDR dbias, unsigned rows,
    unsigned heads, unsigned flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned cap = 16 * 192;
  unsigned n = rows * 16;
  unsigned col = 16 * GetBlockIdx();
  // AIV-only launches may provide extra vector blocks. A block outside
  // the head range would otherwise overwrite the following time step.
  if (col >= heads) return;
  const bool reverse = flags & 1;
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> input;
  TQue<QuePosition::VECOUT, 1> output;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(input, 1, (3*cap + 16) * sizeof(float));
  pipe.InitBuffer(output, 1, (2*cap + 16) * sizeof(float));
  pipe.InitBuffer(work, (8*cap + 32) * sizeof(float));
  auto tmp = input.AllocTensor<bfloat16_t>();
  GlobalTensor<bfloat16_t> ga, gb, glog, gbias;
  ga.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
  gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b));
  glog.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(alog));
  gbias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias));
  DataCopyParams read16(rows, 1, heads / 16 - 1, 0);
  DataCopyParams write16(rows, 1, 0, heads / 16 - 1);
  DataCopyParams read32(rows, 2, heads / 8 - 2, 0);
  DataCopyParams write32(rows, 2, 0, heads / 8 - 2);
  DataCopy(tmp, ga[col], read16);
  DataCopy(tmp[cap], gb[col], read16);
  DataCopy(tmp[2*cap], glog[col], 16);
  DataCopy(tmp[2*cap+16], gbias[col], 16);
  if (reverse) {
    GlobalTensor<float> g1, g2;
    g1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dg));
    g2.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(db));
    auto grad = tmp.ReinterpretCast<float>();
    DataCopy(grad[cap+16], g1[col], read32);
    DataCopy(grad[2*cap+16], g2[col], read32);
  }
  input.EnQue(tmp);
  tmp = input.DeQue<bfloat16_t>();
  auto r = output.AllocTensor<float>();
  auto rb = r.ReinterpretCast<bfloat16_t>();
  auto z = work.Get<float>();
  auto sig = z[cap], sp = z[2*cap], scratch = z[3*cap], ones = z[4*cap];
  auto slope = z[5*cap], coeff = z[6*cap], scale = z[7*cap], delta = z[7*cap+16];
  auto rounded = z[7*cap+32].ReinterpretCast<bfloat16_t>();
  Cast(z, tmp, RoundMode::CAST_NONE, n);
  Cast(sig, tmp[cap], RoundMode::CAST_NONE, n);
  Cast(scale, tmp[2*cap], RoundMode::CAST_NONE, 32);
  Duplicate(ones, 1.f, n);
  PipeBarrier<PIPE_V>();
  Adds(coeff, delta, 0.f, 16);
  PipeBarrier<PIPE_V>();
  for (unsigned pos=16; pos<n; pos*=2) {
    Adds(coeff[pos], coeff, 0.f, pos < n-pos ? pos : n-pos);
    PipeBarrier<PIPE_V>();
  }
  Add(z, z, coeff, n);
  Muls(sig, sig, -1.f, n);
  Exp(scale, scale, 16);
  PipeBarrier<PIPE_V>();
  Exp(sig, sig, n);
  Abs(sp, z, n);
  Maxs(scratch, z, 0.f, n);
  Muls(scale, scale, -1.f, 16);
  PipeBarrier<PIPE_V>();
  Adds(sig, sig, 1.f, n);
  Muls(sp, sp, -1.f, n);
  Adds(coeff, scale, 0.f, 16);
  PipeBarrier<PIPE_V>();
  for (unsigned pos=16; pos<n; pos*=2) {
    Adds(coeff[pos], coeff, 0.f, pos < n-pos ? pos : n-pos);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_V>();
  Div(sig, ones, sig, n);
  Exp(sp, sp, n);
  PipeBarrier<PIPE_V>();
  Cast(rounded, sig, RoundMode::CAST_RINT, n);
  Adds(sp, sp, 1.f, n);
  PipeBarrier<PIPE_V>();
  Cast(sig, rounded, RoundMode::CAST_NONE, n);
  Ln(sp, sp, n);
  PipeBarrier<PIPE_V>();
  Add(sp, sp, scratch, n);
  PipeBarrier<PIPE_V>();
  if (!reverse) {
    Mul(r, sp, coeff, n);
    Adds(r[cap], sig, 0.f, n);
  } else {
    auto grad = tmp.ReinterpretCast<float>();
    Mul(coeff, coeff, grad[cap+16], n);
    Cast(rounded, grad[2*cap+16], RoundMode::CAST_RINT, n);
    Muls(slope, z, -1.f, n);
    Sub(scratch, ones, sig, n);
    PipeBarrier<PIPE_V>();
    Cast(z, rounded, RoundMode::CAST_NONE, n);
    Exp(slope, slope, n);
    Mul(sp, sp, coeff, n);
    Mul(sig, sig, scratch, n);
    PipeBarrier<PIPE_V>();
    Adds(slope, slope, 1.f, n);
    Mul(sig, sig, z, n);
    PipeBarrier<PIPE_V>();
    Div(slope, coeff, slope, n);
    Cast(rb[cap], sig, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(rb, slope, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    if (flags & 2) {
      reduce_time(sp, rows);
      Cast(rb[2*cap], sp, RoundMode::CAST_RINT, 16);
    }
    if (flags & 4) {
      reduce_time(slope, rows);
      Cast(rb[2*cap+16], slope, RoundMode::CAST_RINT, 16);
    }
  }
  output.EnQue(r);
  input.FreeTensor(tmp);
  r = output.DeQue<float>();
  if (!reverse) {
    GlobalTensor<float> gy, gp;
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p));
    DataCopy(gy[col], r, write32);
    DataCopy(gp[col], r[cap], write32);
  } else {
    GlobalTensor<bfloat16_t> gy, gp, dl, dt;
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p));
    rb = r.ReinterpretCast<bfloat16_t>();
    DataCopy(gy[col], rb, write16);
    DataCopy(gp[col], rb[cap], write16);
    if (flags & 2) {
      dl.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dlog));
      DataCopy(dl[col], rb[2*cap], 16);
    }
    if (flags & 4) {
      dt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dbias));
      DataCopy(dt[col], rb[2*cap+16], 16);
    }
  }
  output.FreeTensor(r);
}

extern "C" void launch_npu_decay(void *stream, unsigned char *a, unsigned char *b,
    unsigned char *alog, unsigned char *bias, unsigned char *dg, unsigned char *db,
    unsigned char *y, unsigned char *p, unsigned char *dlog, unsigned char *dbias,
    unsigned rows, unsigned heads, unsigned flags) {
  infiniops_npu_decay<<<heads/16, nullptr, stream>>>(a, b, alog, bias, dg, db, y, p, dlog, dbias,
                                                    rows, heads, flags);
}
