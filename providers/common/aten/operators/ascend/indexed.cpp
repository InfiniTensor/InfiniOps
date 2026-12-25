#include "kernel_operator.h"

using namespace AscendC;

// Each forward task reduces one candidate. Reverse tasks split the feature
// dimension and iterate candidates in order, keeping the dx sum in FP32.
extern "C" __global__ __aicore__ void infiniops_npu_indexed(
    GM_ADDR input, GM_ADDR weights, GM_ADDR ids, GM_ADDR scores, GM_ADDR dx, GM_ADDR dw,
    unsigned width, unsigned count, int64_t pitch, unsigned flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const bool reverse = flags & 1;
  const unsigned task = GetBlockIdx(), start = reverse ? task * 512 : 0;
  if (reverse ? start >= width : task >= count) return;
  const unsigned n = reverse && width - start > 512 ? 512 : width - start;
  constexpr unsigned cap = 5120;
  GlobalTensor<bfloat16_t> x, w, gx, gw;
  GlobalTensor<float> y;
  GlobalTensor<int64_t> indices;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weights));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scores));
  indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ids));
  if (reverse) gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dx));
  if (flags & 2) gw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dw));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, cap * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, cap * sizeof(bfloat16_t));
  pipe.InitBuffer(work, (4*cap + 64) * sizeof(float));
  auto a = work.Get<float>();
  auto b = a[cap], tmp = a[2*cap], sum = a[3*cap], scalar = a[4*cap];
  auto bf = scalar[16].ReinterpretCast<bfloat16_t>();
  auto in = iq.AllocTensor<bfloat16_t>();
  DataCopy(in, x[start], n);
  iq.EnQue(in);
  in = iq.DeQue<bfloat16_t>();
  Cast(a, in, RoundMode::CAST_NONE, n);
  iq.FreeTensor(in);
  if (reverse) {
    Duplicate(sum, 0.f, n);
    for (unsigned j = 0; j < count; ++j) scalar.SetValue(j, y.GetValue(j));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Cast(bf, scalar, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(scalar, bf, RoundMode::CAST_NONE, count);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
  }
  for (unsigned j = reverse ? 0 : task; j < (reverse ? count : task + 1); ++j) {
    auto row = iq.AllocTensor<bfloat16_t>();
    DataCopy(row, w[indices.GetValue(j)*pitch + start], n);
    iq.EnQue(row);
    row = iq.DeQue<bfloat16_t>();
    Cast(b, row, RoundMode::CAST_NONE, n);
    iq.FreeTensor(row);
    PipeBarrier<PIPE_V>();
    if (reverse) {
      const float grad = scalar.GetValue(j);
      Muls(b, b, grad, n);
      if (flags & 2) Muls(tmp, a, grad, n);
      PipeBarrier<PIPE_V>();
      Add(sum, sum, b, n);
      if (flags & 2) {
        auto out = oq.AllocTensor<bfloat16_t>();
        Cast(out, tmp, RoundMode::CAST_RINT, n);
        oq.EnQue(out);
        out = oq.DeQue<bfloat16_t>();
        DataCopy(gw[j*width + start], out, n);
        oq.FreeTensor(out);
      }
    } else {
      Mul(b, b, a, n);
      PipeBarrier<PIPE_V>();
      ReduceSum(scalar, b, tmp, n);
      PipeBarrier<PIPE_V>();
      Cast(bf, scalar, RoundMode::CAST_RINT, 1);
      PipeBarrier<PIPE_V>();
      auto out = oq.AllocTensor<float>();
      Cast(out, bf, RoundMode::CAST_NONE, 1);
      oq.EnQue(out);
      out = oq.DeQue<float>();
      DataCopyExtParams one{1, 4, 0, 0, 0};
      DataCopyPad(y[j], out, one);
      oq.FreeTensor(out);
    }
  }
  if (reverse) {
    auto out = oq.AllocTensor<bfloat16_t>();
    PipeBarrier<PIPE_V>();
    Cast(out, sum, RoundMode::CAST_RINT, n);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(gx[start], out, n);
    oq.FreeTensor(out);
  }
}

extern "C" void launch_npu_indexed(void *stream, unsigned char *x, unsigned char *w,
    unsigned char *ids, unsigned char *scores, unsigned char *dx, unsigned char *dw,
    unsigned width, unsigned k, int64_t pitch) {
  const unsigned tasks = dx ? (width+511)/512 : k;
  infiniops_npu_indexed<<<tasks, nullptr, stream>>>(x, w, ids, scores, dx, dw, width, k,
                                                   pitch, (dx ? 1 : 0) | (dw ? 2 : 0));
}
