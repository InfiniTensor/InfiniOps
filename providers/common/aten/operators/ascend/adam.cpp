#include "kernel_operator.h"

using namespace AscendC;

namespace {
// Compute 1 - beta^t from the complementary probability without losing
// the low bits of 1 - beta at the first few steps.
__aicore__ inline float bias_correction(float complement, int64_t t) {
  float value = 0.f;
  while (t) {
    if (t & 1) value += (1.f - value) * complement;
    complement += (1.f - complement) * complement;
    t >>= 1;
  }
  return value;
}
} // namespace

// One block owns a shard and advances the Int64 counter once, including
// for zero gradients. Only whole 32-byte gradient blocks enter here.
extern "C" __global__ __aicore__ void infiniops_npu_adam(
    GM_ADDR gradient, GM_ADDR weight, GM_ADDR first, GM_ADDR second, GM_ADDR step,
    GM_ADDR parameter, unsigned count, float lr, float decay, float alpha,
    float gamma, float eps) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (GetBlockIdx() != 0) return;
  GlobalTensor<bfloat16_t> grad, param;
  GlobalTensor<float> w, m, v;
  GlobalTensor<int64_t> counter;
  grad.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gradient));
  param.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(parameter));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight));
  m.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(first));
  v.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(second));
  counter.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(step));
  const int64_t next = counter.GetValue(0) + 1;
  const float rate = lr / bias_correction(alpha, next);
  const float inv = 1.f / bias_correction(gamma, next);
  constexpr unsigned tile = 4096;
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, 7 * tile * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, 7 * tile * sizeof(bfloat16_t));
  pipe.InitBuffer(work, 2 * tile * sizeof(float));
  // Use a single scalar transfer, even for an isolated 8-byte step tensor.
  auto updated = oq.AllocTensor<int64_t>();
  updated.SetValue(0, next);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  oq.EnQue(updated);
  updated = oq.DeQue<int64_t>();
  DataCopyExtParams scalar{1, sizeof(int64_t), 0, 0, 0};
  DataCopyPad(counter, updated, scalar);
  oq.FreeTensor(updated);
  auto g = work.Get<float>();
  auto tmp = g[tile];
  for (unsigned i = 0; i < count; i += tile) {
    unsigned n = count - i < tile ? count - i : tile;
    auto in = iq.AllocTensor<float>();
    DataCopy(in, w[i], n);
    DataCopy(in[tile], m[i], n);
    DataCopy(in[2*tile], v[i], n);
    DataCopy(in.ReinterpretCast<bfloat16_t>()[6*tile], grad[i], n);
    iq.EnQue(in);
    in = iq.DeQue<float>();
    auto out = oq.AllocTensor<float>();
    auto mt = out[tile], vt = out[2*tile];
    auto bf = out.ReinterpretCast<bfloat16_t>()[6*tile];
    Cast(g, in.ReinterpretCast<bfloat16_t>()[6*tile], RoundMode::CAST_NONE, n);
    Muls(out, in, decay, n);
    Muls(mt, in[tile], 1.f - alpha, n);
    Muls(vt, in[2*tile], 1.f - gamma, n);
    PipeBarrier<PIPE_V>();
    Muls(tmp, g, alpha, n);
    Mul(g, g, g, n);
    PipeBarrier<PIPE_V>();
    Add(mt, mt, tmp, n);
    Muls(g, g, gamma, n);
    PipeBarrier<PIPE_V>();
    Add(vt, vt, g, n);
    Muls(tmp, mt, rate, n);
    PipeBarrier<PIPE_V>();
    Muls(g, vt, inv, n);
    PipeBarrier<PIPE_V>();
    Sqrt(g, g, n);
    PipeBarrier<PIPE_V>();
    Adds(g, g, eps, n);
    PipeBarrier<PIPE_V>();
    Div(tmp, tmp, g, n);
    PipeBarrier<PIPE_V>();
    Sub(out, out, tmp, n);
    PipeBarrier<PIPE_V>();
    Cast(bf, out, RoundMode::CAST_RINT, n);
    oq.EnQue(out);
    iq.FreeTensor(in);
    out = oq.DeQue<float>();
    DataCopy(w[i], out, n);
    DataCopy(m[i], out[tile], n);
    DataCopy(v[i], out[2*tile], n);
    DataCopy(param[i], out.ReinterpretCast<bfloat16_t>()[6*tile], n);
    oq.FreeTensor(out);
  }
}

extern "C" void launch_npu_adam(void *stream, unsigned char *grad, unsigned char *master,
    unsigned char *m, unsigned char *v, unsigned char *step, unsigned char *param,
    unsigned n, float lr, float decay, float alpha, float gamma, float eps) {
  infiniops_npu_adam<<<1, nullptr, stream>>>(grad, master, m, v, step, param, n,
                                            lr, decay, alpha, gamma, eps);
}
