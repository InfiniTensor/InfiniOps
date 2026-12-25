#include "kernel_operator.h"

using namespace AscendC;

// Fuse the two BF16 rounding boundaries surrounding the device softmax.
// The mask repeats per head. Block assignment does not cross a head.
extern "C" __global__ __aicore__ void infiniops_npu_mask_scale(
    GM_ADDR src, GM_ADDR mask, GM_ADDR dst, unsigned heads,
    unsigned area, float factor) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned cap = 4096;
  GlobalTensor<bfloat16_t> x, m;
  GlobalTensor<float> y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
  m.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mask));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, cap*sizeof(float));
  pipe.InitBuffer(oq, 2, cap*sizeof(float));
  pipe.InitBuffer(work, 2*cap*sizeof(float));
  auto a = work.Get<float>();
  auto b = a[cap];
  const unsigned tiles = (area + cap - 1) / cap;
  for (unsigned i=GetBlockIdx(); i<tiles*heads; i+=GetBlockNum()) {
    const unsigned t = (i%tiles)*cap, offset = i/tiles*area+t;
    const unsigned n = area-t<cap ? area-t : cap;
    DataCopyExtParams halfs{1, n*2, 0, 0, 0};
    auto in = iq.AllocTensor<bfloat16_t>();
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
    DataCopyPad(in, x[offset], halfs, pad);
    DataCopyPad(in[cap], m[t], halfs, pad);
    iq.EnQue(in);
    in = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<float>();
    auto rounded = in[cap];
    Cast(a, in, RoundMode::CAST_NONE, n);
    Cast(b, in[cap], RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Muls(a, a, factor, n);
    PipeBarrier<PIPE_V>();
    Cast(rounded, a, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(a, rounded, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(a, a, b, n);
    PipeBarrier<PIPE_V>();
    Cast(rounded, a, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(out, rounded, RoundMode::CAST_NONE, n);
    iq.FreeTensor(in);
    oq.EnQue(out);
    out = oq.DeQue<float>();
    DataCopyExtParams floats{1, n*4, 0, 0, 0};
    DataCopyPad(y[offset], out, floats);
    oq.FreeTensor(out);
  }
}

extern "C" void launch_npu_mask_scale(void *stream, unsigned char *src, unsigned char *mask,
    unsigned char *dst, unsigned heads, unsigned area, float factor) {
  infiniops_npu_mask_scale<<<24, nullptr, stream>>>(src, mask, dst, heads, area, factor);
}

// The backward pass keeps eight complete rows in UB. Partial dot products
// exclude tail padding, including odd row widths and non-aligned heads.
extern "C" __global__ __aicore__ void infiniops_npu_mask_grad(
    GM_ADDR dprob, GM_ADDR saved, GM_ADDR dscore, unsigned rows, unsigned width, float factor) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned block = 8, cap = block*704;
  const unsigned pitch = (width+15)/16*16, n = pitch*block;
  GlobalTensor<bfloat16_t> in, out;
  GlobalTensor<float> fp;
  in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dprob));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dscore));
  fp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(saved));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, 3*cap*sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 2, cap*sizeof(bfloat16_t));
  pipe.InitBuffer(work, (2*cap+192)*sizeof(float));
  auto grad = work.Get<float>();
  auto tmp = grad[cap], sums = tmp[cap], scale = sums[128];
  DataCopyExtParams bf{block, width*2, 0, 0, 0};
  DataCopyExtParams floats{block, width*4, 0, pitch/8-(width+7)/8, 0};
  DataCopyPadExtParams<bfloat16_t> bpad{false, 0, 0, 0};
  DataCopyPadExtParams<float> fpad{false, 0, 0, 0};
  BinaryRepeatParams broadcast(1, 1, 0, pitch/8, pitch/8, 1);
  for (unsigned i=GetBlockIdx(); i<rows/block; i+=GetBlockNum()) {
    const unsigned start = i*block*width;
    auto data = iq.AllocTensor<bfloat16_t>();
    DataCopyPad(data, in[start], bf, bpad);
    DataCopyPad(data[cap].ReinterpretCast<float>(), fp[start], floats, fpad);
    iq.EnQue(data);
    data = iq.DeQue<bfloat16_t>();
    auto p = data[cap].ReinterpretCast<float>();
    auto y = oq.AllocTensor<bfloat16_t>();
    Cast(grad, data, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp, grad, p, n);
    PipeBarrier<PIPE_V>();
    for (unsigned j=0; j<width; j+=64) {
      const unsigned count = width-j<64 ? width-j : 64;
      WholeReduceSum(sums[j/8], tmp[j], count, block, 1, 1, pitch/8);
    }
    PipeBarrier<PIPE_V>();
    for (unsigned count=(width+63)/64; count>1; count=(count+1)/2) {
      Add(sums, sums, sums[(count+1)/2*block], (count/2)*block);
      PipeBarrier<PIPE_V>();
    }
    Brcb(scale, sums, 1, {1,8});
    PipeBarrier<PIPE_V>();
    for (unsigned j=0; j<pitch; j+=64)
      Sub(grad[j], grad[j], scale, pitch-j<64 ? pitch-j : 64, block, broadcast);
    PipeBarrier<PIPE_V>();
    Mul(tmp, grad, p, n);
    PipeBarrier<PIPE_V>();
    Cast(y, tmp, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(tmp, y, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, factor, n);
    PipeBarrier<PIPE_V>();
    Cast(y, tmp, RoundMode::CAST_RINT, n);
    iq.FreeTensor(data);
    oq.EnQue(y);
    y = oq.DeQue<bfloat16_t>();
    DataCopyPad(out[start], y, bf);
    oq.FreeTensor(y);
  }
}

extern "C" void launch_npu_mask_grad(void *stream, unsigned char *dprob, unsigned char *saved,
    unsigned char *dscore, unsigned rows, unsigned width, float factor) {
  infiniops_npu_mask_grad<<<24, nullptr, stream>>>(dprob, saved, dscore, rows, width, factor);
}
