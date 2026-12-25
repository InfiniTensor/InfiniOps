#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t ce_tile = 4096;
constexpr uint32_t limit = 128;

template<typename T>
__aicore__ inline void load(LocalTensor<T> to, GlobalTensor<T> from, unsigned n) {
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  DataCopyPad(to, from, p, pad);
}

template<typename T>
__aicore__ inline void store(GlobalTensor<T> to, LocalTensor<T> from, unsigned n) {
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPad(to, from, p);
}

template<class T, bool Reverse>
__aicore__ inline void split_rows(GM_ADDR logits, GM_ADDR ids, GM_ADDR maxima, GM_ADDR inverse,
                                 GM_ADDR grad, GM_ADDR result, unsigned rows, unsigned cols, unsigned pitch,
                                 unsigned start, unsigned vocab) {
  GlobalTensor<T> in, out;
  GlobalTensor<float> partial, mx, inv, dy;
  GlobalTensor<int64_t> labels;
  in.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(logits));
  labels.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ids));
  if constexpr (Reverse) {
    mx.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(maxima));
    inv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inverse));
    dy.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(grad));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(result));
  } else partial.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, ce_tile * sizeof(T));
  pipe.InitBuffer(oq, 2, Reverse ? ce_tile * sizeof(T) : 32);
  pipe.InitBuffer(work, (ce_tile * 2 + 32) * sizeof(float));
  auto z = work.Get<float>();
  auto scratch = z[ce_tile], scalar = z[2*ce_tile];
  const unsigned tiles = (cols + ce_tile - 1) / ce_tile;
  for (unsigned idx = GetBlockIdx(); idx < rows * tiles; idx += GetBlockNum()) {
    const unsigned row = idx / tiles, offset = (idx % tiles) * ce_tile;
    const unsigned n = cols - offset > ce_tile ? ce_tile : cols - offset;
    auto t = iq.AllocTensor<T>();
    load(t, in[row * pitch + offset], n);
    iq.EnQue(t);
    const int64_t label = labels.GetValue(row);
    const bool selected = label >= start + offset && label < start + offset + n;
    const unsigned local = selected ? label - start - offset : 0;
    t = iq.DeQue<T>();
    if constexpr (sizeof(T) == 2) Cast(z, t, RoundMode::CAST_NONE, n);
    else Adds(z, t, 0.f, n);
    PipeBarrier<PIPE_V>();
    if constexpr (Reverse) {
      auto y = oq.AllocTensor<T>();
      const float weight = (label < 0 || label >= vocab) ? __builtin_nanf("") : dy.GetValue(row);
      Adds(z, z, -mx.GetValue(row), n);
      PipeBarrier<PIPE_V>();
      Exp(z, z, n);
      PipeBarrier<PIPE_V>();
      Muls(z, z, inv.GetValue(row), n);
      if (selected) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        z.SetValue(local, z.GetValue(local) - 1.f);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
      }
      PipeBarrier<PIPE_V>();
      if constexpr (sizeof(T) == 2) {
        Muls(z, z, weight, n);
        PipeBarrier<PIPE_V>();
        Cast(y, z, RoundMode::CAST_RINT, n);
      } else Muls(y, z, weight, n);
      oq.EnQue(y);
      iq.FreeTensor(t);
      y = oq.DeQue<T>();
      store(out[row * cols + offset], y, n);
      oq.FreeTensor(y);
    } else {
      auto part = oq.AllocTensor<float>();
      ReduceMax(scalar, z, scratch, n, false);
      SetFlag<HardEvent::V_S>(EVENT_ID0);
      WaitFlag<HardEvent::V_S>(EVENT_ID0);
      const float high = scalar.GetValue(0);
      const float score = selected ? z.GetValue(local) : 0.f;
      Adds(z, z, -high, n);
      PipeBarrier<PIPE_V>();
      Exp(z, z, n);
      PipeBarrier<PIPE_V>();
      ReduceSum(scalar, z, scratch, n);
      SetFlag<HardEvent::V_S>(EVENT_ID0);
      WaitFlag<HardEvent::V_S>(EVENT_ID0);
      part.SetValue(0, high);
      part.SetValue(1, scalar.GetValue(0));
      part.SetValue(2, score);
      SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
      oq.EnQue(part);
      iq.FreeTensor(t);
      part = oq.DeQue<float>();
      DataCopy(partial[idx * 8], part, 8);
      oq.FreeTensor(part);
    }
  }
}
} // namespace

extern "C" __global__ __aicore__ void infiniops_ce_blocks(
    GM_ADDR logits, GM_ADDR ids, GM_ADDR maxima, GM_ADDR inverse, GM_ADDR grad, GM_ADDR result,
    unsigned rows, unsigned cols, unsigned pitch, unsigned start, unsigned vocab, unsigned mode) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define RUN(T, R) split_rows<T, R>(logits, ids, maxima, inverse, grad, result, rows, cols, pitch, start, vocab)
  if (mode == 0) RUN(float, false);
  if (mode == 1) RUN(bfloat16_t, false);
  if (mode == 2) RUN(float, true);
  if (mode == 3) RUN(bfloat16_t, true);
#undef RUN
}

extern "C" __global__ __aicore__ void infiniops_ce_combine(
    GM_ADDR partial, GM_ADDR ids, GM_ADDR maxima, GM_ADDR inverse, GM_ADDR loss,
    unsigned rows, unsigned cols) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<float> in, mx, inv, out;
  GlobalTensor<int64_t> labels;
  in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
  labels.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ids));
  mx.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(maxima));
  inv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inverse));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(loss));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, limit * 8 * sizeof(float));
  pipe.InitBuffer(oq, 1, 32 * sizeof(float));
  pipe.InitBuffer(work, limit * 4 * sizeof(float));
  const unsigned tiles = (cols + ce_tile - 1) / ce_tile;
  auto maxima_ub = work.Get<float>();
  auto sums = maxima_ub[limit], scratch = maxima_ub[2*limit], scalar = maxima_ub[3*limit];
  for (unsigned row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
    auto data = iq.AllocTensor<float>();
    DataCopy(data, in[row * tiles * 8], tiles * 8);
    iq.EnQue(data);
    auto y = oq.AllocTensor<float>();
    const int64_t label = labels.GetValue(row);
    data = iq.DeQue<float>();
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (unsigned i=0; i<tiles; ++i) {
      maxima_ub.SetValue(i, data.GetValue(i*8));
      sums.SetValue(i, data.GetValue(i*8 + 1));
    }
    const bool valid = label >= 0 && label < cols;
    const float score = valid ? data.GetValue((label / ce_tile) * 8 + 2) : __builtin_nanf("");
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    ReduceMax(scalar, maxima_ub, scratch, tiles, false);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float high = scalar.GetValue(0);
    Adds(maxima_ub, maxima_ub, -high, tiles);
    PipeBarrier<PIPE_V>();
    Exp(maxima_ub, maxima_ub, tiles);
    PipeBarrier<PIPE_V>();
    Mul(sums, sums, maxima_ub, tiles);
    PipeBarrier<PIPE_V>();
    ReduceSum(scalar, sums, scratch, tiles);
    PipeBarrier<PIPE_V>();
    Ln(y, scalar, 1);
    PipeBarrier<PIPE_V>();
    Adds(y, y, high - score, 1);
    // Reciprocal is only an estimate on 910B. Use a full-precision division.
    Duplicate(scratch, 1.f, 1);
    PipeBarrier<PIPE_V>();
    Div(y[8], scratch, scalar, 1);
    Duplicate(y[16], high, 1);
    oq.EnQue(y);
    iq.FreeTensor(data);
    y = oq.DeQue<float>();
    store(out[row], y, 1);
    store(inv[row], y[8], 1);
    store(mx[row], y[16], 1);
    oq.FreeTensor(y);
  }
}

extern "C" void launch_npu_ce(void *stream, unsigned char *x, unsigned char *ids, unsigned char *mx,
                              unsigned char *inv, unsigned char *loss, unsigned char *result,
                              unsigned rows, unsigned cols, unsigned pitch, unsigned start,
                              unsigned vocab, unsigned mode) {
  infiniops_ce_blocks<<<48, nullptr, stream>>>(x, ids, mx, inv, loss, result, rows, cols, pitch, start, vocab, mode);
  if (mode < 2)
    infiniops_ce_combine<<<rows < 48 ? rows : 48, nullptr, stream>>>(result, ids, mx, inv, loss, rows, cols);
}
