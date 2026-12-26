#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_rms_stats_rows(
    GM_ADDR input, GM_ADDR weight, GM_ADDR result, GM_ADDR stats,
    int64_t rows, int64_t width, float eps, int offset) {
  using namespace AscendC;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  // The second WholeReduceSum consumes one aligned group of up to 64
  // partial sums per row. Keep three rows in UB (192 repeats at most).
  constexpr int cap = 4096, batch = 3, span = batch * cap;
  GlobalTensor<bfloat16_t> x, w, y;
  GlobalTensor<float> r;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(result));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stats));
  TPipe pipe;
  if (width > cap || width % 512) {
    // Arbitrary row lengths use exact-byte transfers and a second pass
    // over x. Reduce each tile in FP32 before accumulating its partial sum.
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, (4 * cap + 32) * sizeof(float));
    auto a = scratch.Get<float>();
    auto tmp = a[cap], reduce = a[2 * cap], scalar = a[3 * cap];
    auto raw = scalar[32].ReinterpretCast<bfloat16_t>();
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
    for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
      float sum = 0.f;
      for (int64_t j = 0; j < width; j += cap) {
        const int n = width - j < cap ? int(width - j) : cap;
        DataCopyExtParams bytes{1, static_cast<uint32_t>(n * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(raw, x[row * width + j], bytes, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(a, raw, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp, a, a, n);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalar, tmp, reduce, n);
        PipeBarrier<PIPE_ALL>();
        sum += scalar.GetValue(0);
      }
      scalar.SetValue(0, sum / float(width) + eps);
      PipeBarrier<PIPE_ALL>();
      Sqrt(scalar, scalar, 1);
      PipeBarrier<PIPE_ALL>();
      float inv = 1.f / scalar.GetValue(0);
      scalar.SetValue(0, inv);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams one{1, 4, 0, 0, 0};
      DataCopyPad(r[row], scalar, one);
      for (int64_t j = 0; j < width; j += cap) {
        const int n = width - j < cap ? int(width - j) : cap;
        DataCopyExtParams bytes{1, static_cast<uint32_t>(n * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(raw, x[row * width + j], bytes, pad);
        DataCopyPad(raw[cap], w[j], bytes, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(a, raw, RoundMode::CAST_NONE, n);
        Cast(tmp, raw[cap], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Muls(a, a, inv, n);
        if (offset) Adds(tmp, tmp, 1.f, n);
        PipeBarrier<PIPE_V>();
        if (!offset) {
          Cast(raw, a, RoundMode::CAST_RINT, n);
          PipeBarrier<PIPE_V>();
          Cast(a, raw, RoundMode::CAST_NONE, n);
          PipeBarrier<PIPE_V>();
        }
        Mul(a, a, tmp, n);
        PipeBarrier<PIPE_V>();
        Cast(raw, a, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(y[row * width + j], raw, bytes);
        PipeBarrier<PIPE_ALL>();
      }
    }
    return;
  }
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, span * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, span * sizeof(bfloat16_t) + 32);
  pipe.InitBuffer(work, (2 * span + cap + 320) * sizeof(float));
  auto u = work.Get<float>();
  auto square = u[span], gamma = u[2 * span], partial = gamma[cap];
  auto sums = partial[192], ones = sums[8], scales = ones[8];
  auto g = iq.AllocTensor<bfloat16_t>();
  const int cols = int(width), groups = cols / 64;
  DataCopy(g, w, cols);
  iq.EnQue(g);
  g = iq.DeQue<bfloat16_t>();
  Cast(gamma, g, RoundMode::CAST_NONE, cols);
  iq.FreeTensor(g);
  Duplicate(ones, 1.f, 8);
  PipeBarrier<PIPE_V>();
  if (offset) Adds(gamma, gamma, 1.f, cols);
  for (int64_t row = GetBlockIdx() * batch; row < rows; row += GetBlockNum() * batch) {
    const int count = rows - row < batch ? int(rows - row) : batch;
    const int n = count * cols;
    auto raw = iq.AllocTensor<bfloat16_t>();
    DataCopy(raw, x[row * width], n);
    iq.EnQue(raw);
    raw = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<bfloat16_t>();
    auto inv = out[span].ReinterpretCast<float>();
    Cast(u, raw, RoundMode::CAST_NONE, n);
    iq.FreeTensor(raw);
    PipeBarrier<PIPE_V>();
    Mul(square, u, u, n);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(partial, square, 64, groups * count, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, partial, groups, count, 1, 1, groups / 8);
    PipeBarrier<PIPE_V>();
    Muls(sums, sums, 1.f / cols, count);
    PipeBarrier<PIPE_V>();
    Adds(sums, sums, eps, count);
    PipeBarrier<PIPE_V>();
    Sqrt(sums, sums, count);
    PipeBarrier<PIPE_V>();
    Div(inv, ones, sums, count);
    PipeBarrier<PIPE_V>();
    // Broadcast in UB without waiting for a vector-to-scalar round trip.
    Brcb(scales, inv, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    for (int i = 0; i < count; ++i)
      Mul(u[i * cols], u[i * cols], scales[i * 8], 64, groups,
          BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    if (!offset) {
      Cast(out, u, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(u, out, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
    }
    for (int i = 0; i < count; ++i)
      Mul(u[i * cols], u[i * cols], gamma, cols);
    PipeBarrier<PIPE_V>();
    Cast(out, u, RoundMode::CAST_RINT, n);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(y[row * width], out, n);
    DataCopyExtParams bytes{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPad(r[row], out[span].ReinterpretCast<float>(), bytes);
    oq.FreeTensor(out);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include "aclrtlaunch_infini_rms_stats_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Rows final : sdk::Implementation<contracts::RmsNormWithStats> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    return active(c) && all_dense({&a.x, &a.w, &a.y, &a.r})
        ? Support::Yes() : Support::No("AscendC RMSNorm statistics require dense Ascend910B2C tensors");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    constexpr unsigned blocks = 48;
    check(aclrtlaunch_infini_rms_stats_rows(blocks, static_cast<aclrtStream>(c.stream),
        ptr(a.x), ptr(a.w), ptr(a.y), ptr(a.r), a.x.size(0), a.x.size(1), v.eps, v.mode));
  }
};
} // namespace
#endif
// ATen can already own the default for this device. Require an explicit policy.
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
