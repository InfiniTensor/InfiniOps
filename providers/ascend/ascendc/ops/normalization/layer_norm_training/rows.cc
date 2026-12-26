#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_ln_forward {
using namespace AscendC;

template<class T>
__aicore__ inline void rows(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR out,
                            GM_ADDR means, GM_ADDR rstd, int64_t count, int n, float eps) {
  constexpr int width = 2048, batch = 32, group = 8;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Eight FP32 rows, four FP32 vectors and eight packed 16-bit rows.
  pipe.InitBuffer(buf, (16 * width + 2 * batch + group * 16 + 16) * sizeof(float));
  auto values = buf.Get<float>();
  auto w = values[8 * width], b = values[9 * width];
  auto work = values[10 * width], reduce = values[11 * width];
  auto raw = values[12 * width].template ReinterpretCast<T>();
  auto m = values[16 * width], s = m[batch], sums = s[batch];
  auto squares = sums[group * 8], variance = squares[group * 8], root = variance[8];
  GlobalTensor<T> src, dst, gamma, beta;
  GlobalTensor<float> mu, inv;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(out));
  mu.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(means));
  inv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstd));
  DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  // Reuse the affine vectors for the entire contiguous stripe.
  if (weight) {
    gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight));
    if constexpr (sizeof(T) == 4) DataCopyPad(w, gamma, copy, pad);
    else DataCopyPad(raw, gamma, copy, pad);
  }
  if (bias) {
    beta.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(bias));
    if constexpr (sizeof(T) == 4) DataCopyPad(b, beta, copy, pad);
    else DataCopyPad(raw[width], beta, copy, pad);
  }
  PipeBarrier<PIPE_ALL>();
  if constexpr (sizeof(T) == 2) {
    if (weight) Cast(w, raw, RoundMode::CAST_NONE, n);
    if (bias) Cast(b, raw[width], RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_ALL>();
  }
  const int64_t first = count * GetBlockIdx() / GetBlockNum();
  const int64_t end = count * (GetBlockIdx() + 1) / GetBlockNum();
  for (int64_t start = first; start < end; start += batch) {
    const int len = end - start < batch ? int(end - start) : batch;
    // Keep local row starts 32-byte aligned. Odd widths use the same
    // arithmetic with a single row and an exact-length padded DMA.
    const int step = n % 8 == 0 ? group : 1;
    for (int i = 0; i < len; i += step) {
      const int k = len - i < step ? len - i : step;
      const int64_t offset = (start + i) * n;
      DataCopyExtParams span{1, static_cast<uint32_t>(k * n * sizeof(T)), 0, 0, 0};
      if constexpr (sizeof(T) == 4) DataCopyPad(values, src[offset], span, pad);
      else {
        DataCopyPad(raw, src[offset], span, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(values, raw, RoundMode::CAST_NONE, k * n);
      }
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < k; ++j) {
        ReduceSum(sums[j * 8], values[j * n], reduce, n);
        PipeBarrier<PIPE_V>();
      }
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < k; ++j) {
        auto x = values[j * n];
        const float mean = sums.GetValue(j * 8) / float(n);
        m.SetValue(i + j, mean);
        // Center before squaring. Do not form E[x*x] - E[x]^2.
        Adds(x, x, -mean, n);
        PipeBarrier<PIPE_V>();
        Mul(work, x, x, n);
        PipeBarrier<PIPE_V>();
        ReduceSum(squares[j * 8], work, reduce, n);
        PipeBarrier<PIPE_V>();
      }
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < k; ++j)
        variance.SetValue(j, squares.GetValue(j * 8) / float(n) + eps);
      PipeBarrier<PIPE_ALL>();
      Sqrt(root, variance, k);
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < k; ++j) {
        auto x = values[j * n];
        const float scale = 1.f / root.GetValue(j);
        s.SetValue(i + j, scale);
        Muls(x, x, scale, n);
        if (weight) {
          PipeBarrier<PIPE_V>();
          Mul(x, x, w, n);
        }
        if (bias) {
          PipeBarrier<PIPE_V>();
          Add(x, x, b, n);
        }
      }
      if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(raw, values, RoundMode::CAST_RINT, k * n);
      }
      PipeBarrier<PIPE_ALL>();
      if constexpr (sizeof(T) == 4) DataCopyPad(dst[offset], values, span);
      else DataCopyPad(dst[offset], raw, span);
      PipeBarrier<PIPE_ALL>();
    }
    // Exact byte counts also at stripe boundaries; no scalar GM writes to shared lines.
    DataCopyExtParams stats{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
    DataCopyPad(mu[start], m, stats);
    DataCopyPad(inv[start], s, stats);
    PipeBarrier<PIPE_ALL>();
  }
}
} // namespace infini_ln_forward

extern "C" __global__ __aicore__ void infini_ln_training_rows(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR m, GM_ADDR s,
    int64_t count, int n, float eps, int dtype) {
  using namespace infini_ln_forward;
  if (dtype == 0) rows<float>(x, w, b, y, m, s, count, n, eps);
  else if (dtype == 1) rows<half>(x, w, b, y, m, s, count, n, eps);
  else rows<bfloat16_t>(x, w, b, y, m, s, count, n, eps);
}
#else
#include "../layer_norm_rows.h"
#include <infini/ops/contracts/layer_norm_training.h>
#include "aclrtlaunch_infini_ln_training_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using Base = ascend::layer_norm_rows::RowPlan<contracts::LayerNormTraining>;
struct Rows final : Base {
  Rows(const Context &ctx, const Args &, const Attrs &) : Base(ctx) {}
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    return ascend::layer_norm_rows::supported(c, a.input);
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto count = a.mean.numel();
    check(aclrtlaunch_infini_ln_training_rows(count < 48 ? count : 48,
        static_cast<aclrtStream>(c.stream), ptr(a.input), a.weight ? ptr(*a.weight) : nullptr,
        a.bias ? ptr(*a.bias) : nullptr, ptr(a.out), ptr(a.mean), ptr(a.rstd),
        count, a.input.size(-1), static_cast<float>(v.eps), type(a.input)));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, Rows)
