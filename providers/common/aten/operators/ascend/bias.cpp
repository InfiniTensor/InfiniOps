#include "kernel_operator.h"

using namespace AscendC;

// Copy the functional backward result to the caller's dx while accumulating
// 48 partial bias gradients in FP32. Each block visits complete rows.
extern "C" __global__ __aicore__ void infiniops_npu_bias_copy(
    GM_ADDR src, GM_ADDR dst, GM_ADDR scratch, unsigned rows, unsigned width) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const unsigned block = GetBlockIdx();
  if (block >= 48) return;
  constexpr unsigned cap = 4352;
  GlobalTensor<bfloat16_t> input, dx;
  GlobalTensor<float> partial;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
  dx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dst));
  partial.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch));
  TPipe pipe;
  TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> io;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(io, 2, cap * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, cap * sizeof(float));
  pipe.InitBuffer(work, cap * sizeof(float));
  auto accum = oq.AllocTensor<float>();
  auto temp = work.Get<float>();
  Duplicate(accum, 0.f, width);
  for (unsigned row=block; row<rows; row+=48) {
    auto data = io.AllocTensor<bfloat16_t>();
    DataCopy(data, input[row*width], width);
    io.EnQue(data);
    data = io.DeQue<bfloat16_t>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(temp, data, RoundMode::CAST_NONE, width);
    PipeBarrier<PIPE_V>();
    Add(accum, accum, temp, width);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dx[row*width], data, width);
    io.FreeTensor(data);
  }
  oq.EnQue(accum);
  accum = oq.DeQue<float>();
  DataCopy(partial[block*width], accum, width);
  oq.FreeTensor(accum);
}

extern "C" __global__ __aicore__ void infiniops_npu_bias_sum(
    GM_ADDR scratch, GM_ADDR db, unsigned width) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const unsigned col = GetBlockIdx() * 128;
  if (col >= width) return;
  const unsigned span = width-col < 128 ? width-col : 128;
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  pipe.InitBuffer(iq, 1, 48*128*sizeof(float));
  pipe.InitBuffer(oq, 1, 128*sizeof(bfloat16_t));
  GlobalTensor<float> partial;
  GlobalTensor<bfloat16_t> bias;
  partial.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch));
  bias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(db));
  auto t = iq.AllocTensor<float>();
  DataCopy(t, partial[col], DataCopyParams(48, span/8, (width-span)/8, 0));
  iq.EnQue(t);
  t = iq.DeQue<float>();
  for (unsigned n=48; n>1; n=(n+1)/2) {
    Add(t, t, t[((n+1)/2)*span], (n/2)*span);
    PipeBarrier<PIPE_V>();
  }
  auto y = oq.AllocTensor<bfloat16_t>();
  Cast(y, t, RoundMode::CAST_RINT, span);
  iq.FreeTensor(t);
  oq.EnQue(y);
  y = oq.DeQue<bfloat16_t>();
  DataCopy(bias[col], y, span);
  oq.FreeTensor(y);
}

extern "C" void launch_npu_bias_copy(void *stream, unsigned char *input, unsigned char *dx,
    unsigned char *scratch, unsigned char *dbias, unsigned rows, unsigned width) {
  infiniops_npu_bias_copy<<<48, nullptr, stream>>>(input, dx, scratch, rows, width);
  infiniops_npu_bias_sum<<<(width+127)/128, nullptr, stream>>>(scratch, dbias, width);
}

namespace {
__aicore__ inline void quick_round(LocalTensor<float> x, LocalTensor<bfloat16_t> temp, unsigned n) {
  PipeBarrier<PIPE_V>();
  Cast(temp, x, RoundMode::CAST_RINT, n);
  PipeBarrier<PIPE_V>();
  Cast(x, temp, RoundMode::CAST_NONE, n);
  PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void infiniops_npu_quick_gelu(
    GM_ADDR src, GM_ADDR arg, GM_ADDR dst, GM_ADDR extra,
    unsigned rows, unsigned width, unsigned reverse) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const unsigned block = GetBlockIdx();
  if (block >= 48) return;
  GlobalTensor<bfloat16_t> x, other, y, pre;
  GlobalTensor<float> partial;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
  other.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(arg));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dst));
  if (reverse) partial.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(extra));
  else pre.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(extra));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, 2*width*sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 2, 2*width*sizeof(bfloat16_t));
  pipe.InitBuffer(work, 6*width*sizeof(float));
  auto a = work.Get<float>();
  auto b = a[width], s = b[width], t = s[width], one = t[width], sums = one[width];
  Duplicate(one, 1.f, width);
  if (reverse) Duplicate(sums, 0.f, width);
  for (unsigned i=block; i<rows; i+=48) {
    auto input = iq.AllocTensor<bfloat16_t>();
    DataCopy(input, x[i*width], width);
    if (reverse || i == block)
      DataCopy(input[width], other[reverse ? i*width : 0], width);
    iq.EnQue(input);
    input = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<bfloat16_t>();
    Cast(a, input, RoundMode::CAST_NONE, width);
    if (reverse || i == block)
      Cast(b, input[width], RoundMode::CAST_NONE, width);
    iq.FreeTensor(input);
    PipeBarrier<PIPE_V>();
    if (!reverse) {
      Add(a, a, b, width);
      quick_round(a, out[width], width);
    }
    Muls(t, a, -1.702f, width);
    quick_round(t, out, width);
    Exp(t, t, width);
    PipeBarrier<PIPE_V>();
    Adds(t, t, 1.f, width);
    PipeBarrier<PIPE_V>();
    Div(s, one, t, width);
    quick_round(s, out, width);
    if (!reverse) {
      Mul(t, a, s, width);
      PipeBarrier<PIPE_V>();
      Cast(out, t, RoundMode::CAST_RINT, width);
    } else {
      Mul(a, a, b, width);
      quick_round(a, out, width);
      Mul(b, b, s, width);
      quick_round(b, out, width);
      Sub(t, one, s, width);
      Mul(a, a, s, width);
      PipeBarrier<PIPE_V>();
      Mul(a, a, t, width);
      quick_round(a, out, width);
      Muls(a, a, 1.702f, width);
      quick_round(a, out, width);
      Add(a, a, b, width);
      quick_round(a, out, width);
      Add(sums, sums, a, width);
      PipeBarrier<PIPE_V>();
    }
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(y[i*width], out, width);
    if (!reverse) DataCopy(pre[i*width], out[width], width);
    oq.FreeTensor(out);
  }
  if (reverse) {
    auto r = oq.AllocTensor<float>();
    Adds(r, sums, 0.f, width);
    oq.EnQue(r);
    r = oq.DeQue<float>();
    DataCopy(partial[block*width], r, width);
    oq.FreeTensor(r);
  }
}

extern "C" void launch_npu_quick_gelu(void *stream, unsigned char *src, unsigned char *arg,
    unsigned char *dst, unsigned char *extra, unsigned char *dbias, unsigned rows, unsigned width) {
  infiniops_npu_quick_gelu<<<48, nullptr, stream>>>(src, arg, dst, extra, rows, width, dbias != nullptr);
  if (dbias) infiniops_npu_bias_sum<<<(width+127)/128, nullptr, stream>>>(extra, dbias, width);
}
