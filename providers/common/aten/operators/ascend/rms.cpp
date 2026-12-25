#include "kernel_operator.h"

using namespace AscendC;

// Each block owns whole rows. Sum and affine transform have separate BF16
// rounding points. The saved statistic is a packed FP32 scalar per row.
extern "C" __global__ __aicore__ void infiniops_npu_rms(
    GM_ADDR input, GM_ADDR skip, GM_ADDR weight, GM_ADDR result, GM_ADDR plus,
    GM_ADDR stat, unsigned rows, unsigned width, float epsilon, unsigned flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned cap = 5120;
  const bool residual = flags & 1, offset = flags & 2;
  GlobalTensor<bfloat16_t> x, w, s, y, sum;
  GlobalTensor<float> r;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(result));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stat));
  if (residual) {
    s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(skip));
    sum.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(plus));
  }
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, 2*cap*sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, (2*cap+16)*sizeof(bfloat16_t));
  pipe.InitBuffer(work, (4*cap+16)*sizeof(float));
  auto a = work.Get<float>();
  auto gamma = a[cap], temp = a[2*cap], scratch = a[3*cap], scalar = a[4*cap];
  auto g = iq.AllocTensor<bfloat16_t>();
  DataCopy(g, w, width);
  iq.EnQue(g);
  g = iq.DeQue<bfloat16_t>();
  Cast(gamma, g, RoundMode::CAST_NONE, width);
  iq.FreeTensor(g);
  PipeBarrier<PIPE_V>();
  if (offset) Adds(gamma, gamma, 1.f, width);
  for (unsigned i = GetBlockIdx(); i < rows; i += GetBlockNum()) {
    auto in = iq.AllocTensor<bfloat16_t>();
    DataCopy(in, x[i*width], width);
    if (residual) DataCopy(in[cap], s[i*width], width);
    iq.EnQue(in);
    auto out = oq.AllocTensor<bfloat16_t>();
    in = iq.DeQue<bfloat16_t>();
    Cast(a, in, RoundMode::CAST_NONE, width);
    if (residual) {
      Cast(temp, in[cap], RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      Add(a, a, temp, width);
      PipeBarrier<PIPE_V>();
      Cast(out[cap], a, RoundMode::CAST_RINT, width);
      PipeBarrier<PIPE_V>();
      Cast(a, out[cap], RoundMode::CAST_NONE, width);
    }
    iq.FreeTensor(in);
    PipeBarrier<PIPE_V>();
    Mul(temp, a, a, width);
    PipeBarrier<PIPE_V>();
    ReduceSum(scalar, temp, scratch, width);
    PipeBarrier<PIPE_V>();
    Muls(scalar, scalar, 1.f / width, 1);
    PipeBarrier<PIPE_V>();
    Adds(scalar, scalar, epsilon, 1);
    PipeBarrier<PIPE_V>();
    auto inv = out[2*cap].ReinterpretCast<float>();
    Sqrt(scalar, scalar, 1);
    Duplicate(scratch, 1.f, 1);
    PipeBarrier<PIPE_V>();
    Div(inv, scratch, scalar, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    Muls(a, a, inv.GetValue(0), width);
    PipeBarrier<PIPE_V>();
    if (!offset) {
      Cast(out, a, RoundMode::CAST_RINT, width);
      PipeBarrier<PIPE_V>();
      Cast(a, out, RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
    }
    Mul(a, a, gamma, width);
    PipeBarrier<PIPE_V>();
    Cast(out, a, RoundMode::CAST_RINT, width);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(y[i*width], out, width);
    if (residual) DataCopy(sum[i*width], out[cap], width);
    DataCopyExtParams single{1, 4, 0, 0, 0};
    DataCopyPad(r[i], out[2*cap].ReinterpretCast<float>(), single);
    oq.FreeTensor(out);
  }
}

extern "C" void launch_npu_rms(void *stream, void *x, void *s, void *w, void *y,
    void *sum, void *r, unsigned rows, unsigned width, float eps, unsigned flags) {
  infiniops_npu_rms<<<24, nullptr, stream>>>(static_cast<unsigned char *>(x),
      static_cast<unsigned char *>(s), static_cast<unsigned char *>(w),
      static_cast<unsigned char *>(y), static_cast<unsigned char *>(sum),
      static_cast<unsigned char *>(r), rows, width, eps, flags);
}
