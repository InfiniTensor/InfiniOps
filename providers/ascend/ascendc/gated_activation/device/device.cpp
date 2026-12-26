#include "kernel_operator.h"

using namespace AscendC;
using BF = bfloat16_t;

template<bool Backward>
__aicore__ inline void gated(GM_ADDR gate, GM_ADDR up, GM_ADDR dy, GM_ADDR out, GM_ADDR dup,
                            int64_t tiles, int64_t width, int64_t gs, int64_t us, int64_t ds,
                            int64_t os, int64_t ps, int64_t act) {
  constexpr int tile = 4096;
  constexpr int reads = Backward ? 3 : 2, writes = Backward ? 2 : 1;
  GlobalTensor<BF> g, u, d, y, p;
  g.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(gate));
  u.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(up));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(out));
  if constexpr (Backward) {
    d.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(dy));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(dup));
  }
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> in;
  TQue<QuePosition::VECOUT, 2> results;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(in, 2, reads * tile * sizeof(BF));
  pipe.InitBuffer(results, 2, writes * tile * sizeof(BF));
  pipe.InitBuffer(scratch, (Backward ? 5 : 4) * tile * sizeof(float));
  auto x = scratch.Get<float>(), a = x[tile], b = a[tile], c = b[tile];
  const int64_t perRow = (width - 1) / tile + 1;
  for (int64_t i = GetBlockIdx(); i < tiles; i += GetBlockNum()) {
    const int64_t row = i / perRow, col = (i % perRow) * tile;
    const int n = width - col < tile ? static_cast<int>(width - col) : tile;
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(BF)), 0, 0, 0};
    DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
    auto input = in.AllocTensor<BF>();
    DataCopyPad(input, g[row * gs + col], copy, pad);
    DataCopyPad(input[tile], u[row * us + col], copy, pad);
    if constexpr (Backward) DataCopyPad(input[2 * tile], d[row * ds + col], copy, pad);
    in.EnQue(input);
    auto src = in.DeQue<BF>();
    auto dst = results.AllocTensor<BF>();
    Cast(x, src, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();

    // 0.5 * (1 + tanh(z)) = sigmoid(2*z). Keep the denominator for
    // the derivative. This form avoids cancellation in the negative tail.
    constexpr float scale = 1.5957691216057308f, cubic = 0.044715f;
    if (act) {
      Mul(a, x, x, n);
      PipeBarrier<PIPE_V>();
      Muls(b, a, -scale * cubic, n);
      PipeBarrier<PIPE_V>();
      Adds(a, b, -scale, n);
      PipeBarrier<PIPE_V>();
      Mul(a, a, x, n);
    } else {
      Muls(a, x, -1.0f, n);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (Backward) {
      // Recover sigmoid(-z) directly, since 1 - sigmoid(z) loses
      // significant bits for positive z in the GELU slope.
      if (act) Muls(c[tile], a, -1.0f, n);
    }
    Exp(b, a, n);
    PipeBarrier<PIPE_V>();
    Adds(a, b, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Div(b, x, a, n);
    if constexpr (Backward) {
      if (act) Exp(c, c[tile], n);
    } else {
      Cast(c, src[tile], RoundMode::CAST_NONE, n);
    }
    PipeBarrier<PIPE_V>();
    Cast(dst, b, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    if constexpr (!Backward) {
      Cast(x, dst, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Mul(a, x, c, n);
      PipeBarrier<PIPE_V>();
      Cast(dst, a, RoundMode::CAST_RINT, n);
    } else {
      auto grad = c[tile];
      if (act) Adds(b, c, 1.0f, n);
      Cast(grad, src[2 * tile], RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Cast(c, src[tile], RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      // Both BF16 intermediates stay in UB. Keep the FP32 sigmoid
      // denominators in a and b, independent of the rounded products.
      Mul(c, c, grad, n);
      PipeBarrier<PIPE_V>();
      Cast(dst[tile], c, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(c, dst, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Mul(c, c, grad, n);
      PipeBarrier<PIPE_V>();
      Cast(grad, dst[tile], RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Cast(dst[tile], c, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Duplicate(c, 1.0f, n);
      PipeBarrier<PIPE_V>();
      Div(a, c, a, n);
      if (act) Div(b, c, b, n);
      PipeBarrier<PIPE_V>();
      if (act) {
        // s + (x * z'(x) * sigmoid(-z)) * s. Outside +/-16 the
        // FP32 sigmoid pair has already saturated. Bound just the
        // polynomial factor to preserve the limiting slopes at +/-inf.
        Mins(c, x, 16.0f, n);
        PipeBarrier<PIPE_V>();
        Maxs(x, c, -16.0f, n);
        PipeBarrier<PIPE_V>();
        Mul(c, x, x, n);
        PipeBarrier<PIPE_V>();
        Muls(c, c, (scale * cubic) * 3.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(c, c, scale, n);
        PipeBarrier<PIPE_V>();
        Mul(c, c, x, n);
        PipeBarrier<PIPE_V>();
        Mul(c, c, b, n);
        PipeBarrier<PIPE_V>();
        Mul(b, c, a, n);
        PipeBarrier<PIPE_V>();
        Add(c, a, b, n);
      } else {
        // SiLU uses s * (1 + x * (1 - s)) before scaling by dy*up.
        Sub(b, c, a, n);
        PipeBarrier<PIPE_V>();
        Mul(c, b, x, n);
        PipeBarrier<PIPE_V>();
        Adds(b, c, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Mul(c, a, b, n);
      }
      PipeBarrier<PIPE_V>();
      Mul(b, c, grad, n);
      PipeBarrier<PIPE_V>();
      Cast(dst, b, RoundMode::CAST_RINT, n);
    }
    in.FreeTensor(src);
    results.EnQue(dst);
    auto ready = results.DeQue<BF>();
    DataCopyPad(y[row * os + col], ready, copy);
    if constexpr (Backward) DataCopyPad(p[row * ps + col], ready[tile], copy);
    results.FreeTensor(ready);
  }
}

extern "C" __global__ __aicore__ void infini_gated_activation(
    GM_ADDR gate, GM_ADDR up, GM_ADDR dy, GM_ADDR out, GM_ADDR dup,
    int64_t tiles, int64_t width, int64_t gs, int64_t us, int64_t ds,
    int64_t os, int64_t ps, int64_t act, int64_t backward) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (backward)
    gated<true>(gate, up, dy, out, dup, tiles, width, gs, us, ds, os, ps, act);
  else
    gated<false>(gate, up, dy, out, dup, tiles, width, gs, us, ds, os, ps, act);
}
