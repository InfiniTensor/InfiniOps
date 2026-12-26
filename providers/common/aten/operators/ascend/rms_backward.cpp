#include "kernel_operator.h"

using namespace AscendC;

// Each AIV handles a consecutive range of whole rows. Broadcast the saved
// inverse RMS once per row and keep both it and the projection in vector UB.
extern "C" __global__ __aicore__ void infiniops_npu_rms_backward(
    GM_ADDR grad, GM_ADDR input, GM_ADDR weight, GM_ADDR stat, GM_ADDR output,
    GM_ADDR partial, unsigned rows, unsigned width, unsigned parts, unsigned offset, unsigned need_dw) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  // A vector launch can expose more AIV indices than logical partitions.
  // Bound both the row ranges and the partial buffer by the host allocation.
  const unsigned part = GetBlockIdx();
  if (part >= parts) return;
  GlobalTensor<bfloat16_t> dy, x, w, dx;
  GlobalTensor<float> r, sums;
  dy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(grad));
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stat));
  dx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
  if (need_dw) sums.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));

  const unsigned first = rows * part / parts;
  const unsigned end = rows * (part + 1) / parts;
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 1> oq, pq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, 2 * width * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, width * sizeof(bfloat16_t));
  pipe.InitBuffer(pq, 1, width * sizeof(float));
  pipe.InitBuffer(work, (5 * width + 384) * sizeof(float));
  auto gamma = work.Get<float>();
  auto u = gamma[width], g = u[width], p = g[width], tmp = p[width];
  auto inv = tmp[width], dot = inv[256], scale = dot[64];
  auto acc = pq.AllocTensor<float>();
  auto init = iq.AllocTensor<bfloat16_t>();
  DataCopy(init, w, width);
  DataCopyExtParams bytes{1, (end - first) * 4, 0, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(init[width].ReinterpretCast<float>(), r[first], bytes, pad);
  iq.EnQue(init);
  init = iq.DeQue<bfloat16_t>();
  Cast(gamma, init, RoundMode::CAST_NONE, width);
  Brcb(inv, init[width].ReinterpretCast<float>(), (end - first + 7) / 8, {1, 8});
  iq.FreeTensor(init);
  PipeBarrier<PIPE_V>();
  if (offset) Adds(gamma, gamma, 1.f, width);
  if (need_dw) Duplicate(acc, 0.f, width);

  BinaryRepeatParams broadcast(1, 1, 0, 8, 8, 0);
  auto head = iq.AllocTensor<bfloat16_t>();
  DataCopy(head, x[first * width], width);
  DataCopy(head[width], dy[first * width], width);
  iq.EnQue(head);
  for (unsigned i = first; i < end; ++i) {
    if (i + 1 < end) {
      auto next = iq.AllocTensor<bfloat16_t>();
      DataCopy(next, x[(i + 1) * width], width);
      DataCopy(next[width], dy[(i + 1) * width], width);
      iq.EnQue(next);
    }
    auto in = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<bfloat16_t>();
    auto ri = inv[(i - first) * 8];
    Cast(u, in, RoundMode::CAST_NONE, width);
    Cast(g, in[width], RoundMode::CAST_NONE, width);
    iq.FreeTensor(in);
    PipeBarrier<PIPE_V>();
    Mul(u, u, ri, 64, width / 64, broadcast);
    Mul(p, g, gamma, width);
    PipeBarrier<PIPE_V>();

    // STD rounds dy*w for dx, but rounds only u for dw. Keep u in FP32
    // for the projection in both modes.
    if (!offset) {
      Cast(out, p, RoundMode::CAST_RINT, width);
      PipeBarrier<PIPE_V>();
      Cast(p, out, RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      if (need_dw) {
        Cast(out, u, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(tmp, out, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
      }
    }
    if (need_dw) {
      Mul(g, g, offset ? u : tmp, width);
      PipeBarrier<PIPE_V>();
      Add(acc, acc, g, width);
    }
    Mul(tmp, p, u, width);
    PipeBarrier<PIPE_V>();
    ReduceSum(dot, tmp, g, width);
    PipeBarrier<PIPE_V>();
    Muls(dot, dot, 1.f / width, 1);
    PipeBarrier<PIPE_V>();
    Brcb(scale, dot, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(tmp, u, scale, 64, width / 64, broadcast);
    PipeBarrier<PIPE_V>();
    Sub(p, p, tmp, width);
    PipeBarrier<PIPE_V>();
    Mul(p, p, ri, 64, width / 64, broadcast);
    PipeBarrier<PIPE_V>();
    Cast(out, p, RoundMode::CAST_RINT, width);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(dx[i * width], out, width);
    oq.FreeTensor(out);
  }
  if (need_dw) {
    pq.EnQue(acc);
    acc = pq.DeQue<float>();
    DataCopy(sums[part * width], acc, width);
  }
  pq.FreeTensor(acc);
}

// Disjoint column tiles, fixed FP32 reduction order, no atomics.
extern "C" __global__ __aicore__ void infiniops_npu_rms_dw(
    GM_ADDR partial, GM_ADDR result, unsigned width, unsigned parts) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned tile = 128;
  const unsigned start = GetBlockIdx() * tile;
  if (start >= width) return;
  GlobalTensor<float> sums;
  GlobalTensor<bfloat16_t> dw;
  sums.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
  dw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(result));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  pipe.InitBuffer(iq, 1, parts * tile * sizeof(float));
  pipe.InitBuffer(oq, 1, tile * sizeof(bfloat16_t));
  auto a = iq.AllocTensor<float>();
  DataCopyParams spans{static_cast<uint16_t>(parts), tile / 8,
                       static_cast<uint16_t>((width - tile) / 8), 0};
  DataCopy(a, sums[start], spans);
  iq.EnQue(a);
  a = iq.DeQue<float>();
  for (unsigned n = parts * tile / 2; n >= tile; n /= 2) {
    Add(a, a, a[n], n);
    PipeBarrier<PIPE_V>();
  }
  auto out = oq.AllocTensor<bfloat16_t>();
  Cast(out, a, RoundMode::CAST_RINT, tile);
  iq.FreeTensor(a);
  oq.EnQue(out);
  out = oq.DeQue<bfloat16_t>();
  DataCopy(dw[start], out, tile);
  oq.FreeTensor(out);
}

extern "C" void launch_npu_rms_backward(void *stream, void *dy, void *x, void *w, void *r,
                                        void *dx, void *dw, void *partial, unsigned rows,
                                        unsigned width, unsigned parts, unsigned offset) {
  auto ptr = [](void *p) { return static_cast<unsigned char *>(p); };
  infiniops_npu_rms_backward<<<parts, nullptr, stream>>>(
      ptr(dy), ptr(x), ptr(w), ptr(r), ptr(dx), ptr(partial), rows, width, parts, offset, dw != nullptr);
  if (dw)
    infiniops_npu_rms_dw<<<width / 128, nullptr, stream>>>(ptr(partial), ptr(dw), width, parts);
}
