#include "kernel_operator.h"
using namespace AscendC;
namespace {
using BF = bfloat16_t;
using Vec = LocalTensor<float>;
constexpr unsigned M = 24, D = 256, N = M * D;
__aicore__ inline void fence() { PipeBarrier<PIPE_V>(); }
__aicore__ inline void rounded(Vec x, LocalTensor<BF> buf, unsigned n) {
  Cast(buf, x, RoundMode::CAST_RINT, n);
  fence();
  Cast(x, buf, RoundMode::CAST_NONE, n);
  fence();
}

// Match the FP32 reference's four independent eight-lane accumulators.
// The horizontal fold is ordered too. WholeReduceSum has a different tree
// and can put a BF16 affine or projected gradient on the other side of a tie.
__aicore__ inline void mean(Vec x, Vec transposed, Vec dst, LocalTensor<uint32_t> offsets,
                            unsigned rows, unsigned d) {
  const uint8_t stride = d / 8;
  const BinaryRepeatParams p(1, 1, 1, stride, stride, stride);
  for (unsigned col = 32; col < d; col += 32) {
    Add(x, x, x[col], 32, rows, p);
    fence();
  }
  for (unsigned col = 8; col < 32; col += 8) {
    Add(x, x, x[col], 8, rows, p);
    fence();
  }
  Gather(transposed, x, offsets, 0, M * 8);
  fence();
  for (unsigned i = 1; i < 8; ++i) {
    Add(transposed, transposed, transposed[i * M], rows);
    fence();
  }
  Muls(dst, transposed, 1.f / d, rows);
  fence();
}

// z stores the sine products in their original positions. The adjoint
// rotates these products, while the forward rotates the values first.
__aicore__ inline void rotate(Vec x, Vec z, Vec c, Vec s, LocalTensor<BF> scratch,
                              unsigned rows, unsigned d, unsigned r, bool adjoint) {
  const uint8_t stride = d / 8;
  const BinaryRepeatParams table(1, 1, 1, stride, stride, 0);
  const BinaryRepeatParams dense(1, 1, 1, stride, stride, stride);
  const unsigned half = r / 2;
  if (r != d) {
    Duplicate(z, 0.f, rows * d);
    fence();
  }
  for (unsigned i = 0; i < half; i += 64) {
    const unsigned n = half - i < 64 ? half - i : 64;
    Mul(z[i], x[i], s[adjoint ? i : i + half], n, rows, table);
    Mul(z[i + half], x[i + half], s[adjoint ? i + half : i], n, rows, table);
  }
  fence();
  for (unsigned i = 0; i < r; i += 64) Mul(x[i], x[i], c[i], 64, rows, table);
  fence();
  rounded(z, scratch, rows * d);
  rounded(x, scratch, rows * d);
  for (unsigned i = 0; i < half; i += 64) {
    const unsigned n = half - i < 64 ? half - i : 64;
    const unsigned left = adjoint ? i + half : i, right = adjoint ? i : i + half;
    Sub(x[left], x[left], z[right], n, rows, dense);
    Add(x[right], x[right], z[left], n, rows, dense);
  }
  fence();
}

__aicore__ inline void finish(GM_ADDR partial, GM_ADDR weight, unsigned first, unsigned count, unsigned d) {
  if (!weight) return;
  GlobalTensor<float> src;
  GlobalTensor<BF> dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial) + first * d);
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(weight));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> input;
  TQue<QuePosition::VECOUT, 1> output;
  pipe.InitBuffer(input, 1, 48 * D * sizeof(float));
  pipe.InitBuffer(output, 1, D * sizeof(BF));
  auto x = input.AllocTensor<float>();
  DataCopy(x, src, count * d);
  input.EnQue(x);
  x = input.DeQue<float>();
  while (count > 1) {
    const unsigned next = (count + 1) / 2;
    Add(x, x, x[next * d], (count - next) * d);
    fence();
    count = next;
  }
  auto out = output.AllocTensor<BF>();
  Cast(out, x, RoundMode::CAST_RINT, d);
  input.FreeTensor(x);
  output.EnQue(out);
  out = output.DeQue<BF>();
  DataCopy(dst, out, d);
  output.FreeTensor(out);
}

template<bool Grad>
__aicore__ inline void compute(GM_ADDR input, GM_ADDR weight, GM_ADDR cosine, GM_ADDR sine,
    GM_ADDR stats, GM_ADDR upstream, GM_ADDR result, GM_ADDR partial, bool dw,
    unsigned tokens, unsigned rows, unsigned pitch, unsigned d, unsigned r, float eps,
    unsigned offset, unsigned first, unsigned blocks) {
  GlobalTensor<BF> x, w, co, si, g, y;
  GlobalTensor<float> inv, sums;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(weight));
  co.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(cosine));
  si.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(sine));
  inv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stats));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(result));
  if constexpr (Grad) {
    g.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(upstream));
    if (dw) sums.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
  }

  TPipe pipe;
  TQue<QuePosition::VECIN, 1> read;
  TQue<QuePosition::VECOUT, 1> write;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(read, 1, (2 * N + 4 * D) * sizeof(BF));
  pipe.InitBuffer(write, 1, (N + 2 * D) * sizeof(BF));
  pipe.InitBuffer(work, (3 * N + 9 * D) * sizeof(float));
  auto a = work.Get<float>(), b = a[N], z = b[N];
  auto gamma = z[N], c = gamma[D], s = c[D], scale = s[D], acc = scale[D];
  auto transpose = acc[D];
  auto index = transpose[D].ReinterpretCast<uint32_t>();
  auto stat = transpose[2 * D], factor = stat[D];
  const unsigned n = rows * d;
  const uint8_t step = d / 8;
  const BinaryRepeatParams row(1, 1, 0, step, step, 1);
  const BinaryRepeatParams broad(1, 1, 1, step, step, 0);
  DataCopyParams gather{static_cast<uint16_t>(rows), static_cast<uint16_t>(d / 16),
                        static_cast<uint16_t>((pitch - d) / 16), 0};
  DataCopyExtParams length{1, rows * 4, 0, 0, 0};
  auto raw = read.AllocTensor<BF>();
  DataCopy(raw, w, d);
  read.EnQue(raw);
  // Clamp inactive lanes so even speculative gathers address initialized rows.
  for (unsigned i = 0; i < M; ++i) index.SetValue(i, i < rows ? i * d * 4 : 0);
  PipeBarrier<PIPE_ALL>();
  auto idx = index.ReinterpretCast<int32_t>();
  for (unsigned i = 1; i < 8; ++i) Adds(idx[M * i], idx, int32_t(i * 4), M);
  raw = read.DeQue<BF>();
  Cast(gamma, raw, RoundMode::CAST_NONE, d);
  read.FreeTensor(raw);
  Duplicate(acc, 0.f, d);
  fence();
  if (offset) Adds(gamma, gamma, 1.f, d);

  for (unsigned t = first; t < tokens; t += blocks) {
    auto in = read.AllocTensor<BF>();
    DataCopy(in, x[t * rows * pitch], gather);
    DataCopy(in[2 * N], co[t * r], r);
    DataCopy(in[2 * N + D], si[t * r], r);
    if constexpr (Grad) {
      DataCopy(in[N], g[t * n], n);
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.f};
      DataCopyPad(in[2 * N + 2 * D].ReinterpretCast<float>(), inv[t * rows], length, pad);
    }
    read.EnQue(in);
    in = read.DeQue<BF>();
    auto out = write.AllocTensor<BF>();
    Cast(a, in, RoundMode::CAST_NONE, n);
    Cast(c, in[2 * N], RoundMode::CAST_NONE, r);
    Cast(s, in[2 * N + D], RoundMode::CAST_NONE, r);
    if constexpr (Grad) {
      Cast(b, in[N], RoundMode::CAST_NONE, n);
      DataCopy(stat, in[2 * N + 2 * D].ReinterpretCast<float>(), (rows + 7) / 8 * 8);
    }
    read.FreeTensor(in);
    fence();
    if constexpr (!Grad) {
      Mul(z, a, a, n);
      fence();
      mean(z, transpose, factor, index, rows, d);
      Adds(factor, factor, eps, rows);
      // The vector sqrt/div pair on 910B2C differs by up to a few ULPs.
      // Only the per-head statistics cross to the scalar unit in UB.
      PipeBarrier<PIPE_ALL>();
      for (unsigned h = 0; h < rows; ++h) {
        const float root = sqrt(factor.GetValue(h));
        stat.SetValue(h, 1.f / root);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(out[N].ReinterpretCast<float>(), stat, (rows + 7) / 8 * 8);
    }
    Brcb(scale, stat, (rows + 7) / 8, {1, 8});
    fence();
    for (unsigned i = 0; i < d; i += 64) Mul(a[i], a[i], scale, 64, rows, row);
    fence();
    if constexpr (!Grad) {
      if (!offset) rounded(a, out, n);
      for (unsigned i = 0; i < d; i += 64) Mul(a[i], a[i], gamma[i], 64, rows, broad);
      fence();
      rounded(a, out, n);
      rotate(a, z, c, s, out, rows, d, r, false);
    } else {
      rotate(b, z, c, s, out, rows, d, r, true);
      rounded(b, out, n);
      if (dw) {
        if (offset) Mul(z, a, b, n);
        else {
          Cast(out, a, RoundMode::CAST_RINT, n);
          fence();
          Cast(z, out, RoundMode::CAST_NONE, n);
          fence();
          Mul(z, z, b, n);
        }
        fence();
        for (unsigned count = rows; count > 1; count = (count + 1) / 2) {
          Add(z, z, z[((count + 1) / 2) * d], (count / 2) * d);
          fence();
        }
        Add(acc, acc, z, d);
        fence();
      }
      for (unsigned i = 0; i < d; i += 64) Mul(b[i], b[i], gamma[i], 64, rows, broad);
      fence();
      if (!offset) rounded(b, out, n);
      Mul(z, a, b, n);
      fence();
      mean(z, transpose, factor, index, rows, d);
      Brcb(transpose, factor, (rows + 7) / 8, {1, 8});
      fence();
      for (unsigned i = 0; i < d; i += 64) Mul(a[i], a[i], transpose, 64, rows, row);
      fence();
      Sub(a, b, a, n);
      fence();
      for (unsigned i = 0; i < d; i += 64) Mul(a[i], a[i], scale, 64, rows, row);
      fence();
    }
    Cast(out, a, RoundMode::CAST_RINT, n);
    write.EnQue(out);
    out = write.DeQue<BF>();
    DataCopy(y[t * n], out, n);
    if constexpr (!Grad) DataCopyPad(inv[t * rows], out[N].ReinterpretCast<float>(), length);
    write.FreeTensor(out);
  }
  if (dw) {
    auto tmp = write.AllocTensor<float>();
    DataCopy(tmp, acc, d);
    write.EnQue(tmp);
    tmp = write.DeQue<float>();
    DataCopy(sums[GetBlockIdx() * d], tmp, d);
    write.FreeTensor(tmp);
  }
}
} // namespace

extern "C" __global__ __aicore__ void infini_qkr(
    GM_ADDR q, GM_ADDR k, GM_ADDR wq, GM_ADDR wk, GM_ADDR c, GM_ADDR s, GM_ADDR rq, GM_ADDR rk,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR yq, GM_ADDR yk, GM_ADDR dwq, GM_ADDR dwk, GM_ADDR partial,
    unsigned t, unsigned hq, unsigned hk, unsigned qp, unsigned kp, unsigned d, unsigned r,
    float eps, unsigned offset, unsigned nq, unsigned nk, unsigned phase) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const unsigned id = GetBlockIdx();
  if (phase == 2) {
    if (id == 0) finish(partial, dwq, 0, nq, d);
    else finish(partial, dwk, nq, nk, d);
    return;
  }
  const bool side = id < nq;
  if (phase == 0)
    compute<false>(side ? q : k, side ? wq : wk, c, s, side ? rq : rk, nullptr, side ? yq : yk,
                   nullptr, false, t, side ? hq : hk, side ? qp : kp, d, r, eps, offset,
                   side ? id : id - nq, side ? nq : nk);
  else
    compute<true>(side ? q : k, side ? wq : wk, c, s, side ? rq : rk, side ? dq : dk, side ? yq : yk,
                  partial, side ? dwq != nullptr : dwk != nullptr, t, side ? hq : hk, side ? qp : kp,
                  d, r, eps, offset, side ? id : id - nq, side ? nq : nk);
}
