#include "kernel_operator.h"

using namespace AscendC;

// A block owns all time steps for 32 channels. The causal halo and the
// adjoint halo are zero-filled in UB, so neither needs a global temporary.
extern "C" __global__ __aicore__ void infiniops_npu_depthwise(
    GM_ADDR src, GM_ADDR taps, GM_ADDR grad, GM_ADDR dst, GM_ADDR dtaps,
    unsigned rows, unsigned width, unsigned flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned tile = 32, cap = 160 * tile, halo = 3 * tile;
  const unsigned col = GetBlockIdx() * tile;
  if (col >= width) return;
  const bool reverse = flags & 1;
  const unsigned n = rows * tile, repeats = (rows + 1) / 2;
  GlobalTensor<bfloat16_t> gx, gw, gy, gd, gdw;
  gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
  gw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(taps));
  gy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dst));
  if (reverse) gd.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(grad));
  if (flags & 2) gdw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dtaps));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, (2 * cap + 4 * tile) * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, (cap + 4 * tile) * sizeof(bfloat16_t));
  pipe.InitBuffer(work, (6 * cap + 2 * halo + 8 * tile) * sizeof(float));
  auto in = iq.AllocTensor<bfloat16_t>();
  const auto stride = (width - tile) / 16;
  DataCopy(in, gx[col], DataCopyParams(rows, 2, stride, 0));
  DataCopy(in[cap], gw[col], DataCopyParams(4, 2, stride, 0));
  if (reverse) DataCopy(in[cap+4*tile], gd[col], DataCopyParams(rows, 2, stride, 0));
  iq.EnQue(in);
  in = iq.DeQue<bfloat16_t>();
  auto out = oq.AllocTensor<bfloat16_t>();
  auto x = work.Get<float>();
  auto du = x[cap+halo], acc = du[cap+halo], temp = acc[cap];
  auto sig = temp[cap], one = sig[cap], weight = one[cap];
  Duplicate(x, 0.f, halo);
  Cast(x[halo], in, RoundMode::CAST_NONE, n);
  if (rows & 1) Duplicate(x[halo+n], 0.f, tile);
  for (unsigned j=0; j<4; ++j) {
    Cast(weight[j*64], in[cap+j*tile], RoundMode::CAST_NONE, tile);
    Cast(weight[j*64+tile], in[cap+j*tile], RoundMode::CAST_NONE, tile);
  }
  Duplicate(one, 1.f, n);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
  for (unsigned j=0; j<4; ++j) {
    Mul(j ? temp : acc, x[j*tile], weight[j*64], 64, repeats, broadcast);
    PipeBarrier<PIPE_V>();
    if (j) {
      Add(acc, acc, temp, n);
      PipeBarrier<PIPE_V>();
    }
  }
  // The public contract rounds the convolution before SiLU, and the
  // upstream derivative before applying the transposed filter.
  Cast(out, acc, RoundMode::CAST_RINT, n);
  PipeBarrier<PIPE_V>();
  Cast(acc, out, RoundMode::CAST_NONE, n);
  PipeBarrier<PIPE_V>();
  Muls(temp, acc, -1.f, n);
  PipeBarrier<PIPE_V>();
  Exp(temp, temp, n);
  PipeBarrier<PIPE_V>();
  Adds(temp, temp, 1.f, n);
  PipeBarrier<PIPE_V>();
  Div(sig, one, temp, n);
  PipeBarrier<PIPE_V>();
  if (!reverse) {
    Mul(temp, acc, sig, n);
    PipeBarrier<PIPE_V>();
    Cast(out, temp, RoundMode::CAST_RINT, n);
  } else {
    Sub(temp, one, sig, n);
    Cast(du, in[cap+4*tile], RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Mul(temp, acc, temp, n);
    PipeBarrier<PIPE_V>();
    Adds(temp, temp, 1.f, n);
    PipeBarrier<PIPE_V>();
    Mul(temp, temp, sig, n);
    PipeBarrier<PIPE_V>();
    Mul(temp, temp, du, n);
    PipeBarrier<PIPE_V>();
    Cast(out, temp, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(du, out, RoundMode::CAST_NONE, n);
    Duplicate(du[n], 0.f, halo + (rows & 1)*tile);
    PipeBarrier<PIPE_V>();
    for (unsigned j=0; j<4; ++j) {
      Mul(j ? temp : acc, du[j*tile], weight[(3-j)*64], 64, repeats, broadcast);
      PipeBarrier<PIPE_V>();
      if (j) {
        Add(acc, acc, temp, n);
        PipeBarrier<PIPE_V>();
      }
    }
    Cast(out, acc, RoundMode::CAST_RINT, n);
    if (flags & 2) {
      for (unsigned j=0; j<4; ++j) {
        Mul(temp, du, x[j*tile], n);
        PipeBarrier<PIPE_V>();
        for (unsigned count=rows; count>1; count=(count+1)/2) {
          Add(temp, temp, temp[((count+1)/2)*tile], (count/2)*tile);
          PipeBarrier<PIPE_V>();
        }
        Cast(out[cap+j*tile], temp, RoundMode::CAST_RINT, tile);
        PipeBarrier<PIPE_V>();
      }
    }
  }
  iq.FreeTensor(in);
  oq.EnQue(out);
  out = oq.DeQue<bfloat16_t>();
  DataCopy(gy[col], out, DataCopyParams(rows, 2, 0, stride));
  if (flags & 2) DataCopy(gdw[col], out[cap], DataCopyParams(4, 2, 0, stride));
  oq.FreeTensor(out);
}

extern "C" void launch_npu_depthwise(void *stream, unsigned char *x, unsigned char *w,
    unsigned char *dy, unsigned char *y, unsigned char *dw, unsigned rows, unsigned width) {
  infiniops_npu_depthwise<<<width/32, nullptr, stream>>>(x, w, dy, y, dw, rows, width,
                                                        (dy ? 1 : 0) | (dw ? 2 : 0));
}
