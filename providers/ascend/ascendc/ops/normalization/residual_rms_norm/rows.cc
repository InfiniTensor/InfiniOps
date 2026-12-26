#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_residual_stats(
    GM_ADDR input, GM_ADDR skip, GM_ADDR weight, GM_ADDR plus, GM_ADDR result,
    GM_ADDR stats, unsigned rows, unsigned width, float eps, unsigned offset) {
  using namespace AscendC;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<bfloat16_t> x, s, w, sum, y;
  GlobalTensor<float> r;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(skip));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
  sum.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(plus));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(result));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stats));

  // Two reductions over groups of 64 avoid a round trip through scalar
  // registers. The intermediate row stride must be a whole 32-byte block.
  const bool grouped = width <= 4096;
  const unsigned batch = grouped ? (width <= 1024 ? 8 : 8192 / width) : 1;
  const unsigned span = width * batch;
  const unsigned groups = width / 64;
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, 2 * span * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, 2 * span * sizeof(bfloat16_t) + 32);
  pipe.InitBuffer(work, (2 * span + width + 320) * sizeof(float));
  auto u = work.Get<float>();
  auto tmp = u[span], gamma = tmp[span], partial = gamma[width];
  auto ss = partial[192], ones = ss[8], scales = ones[8], divisor = scales[64];
  auto init = iq.AllocTensor<bfloat16_t>();
  DataCopy(init, w, width);
  iq.EnQue(init);
  init = iq.DeQue<bfloat16_t>();
  Cast(gamma, init, RoundMode::CAST_NONE, width);
  iq.FreeTensor(init);
  Duplicate(ones, 1.f, 8);
  Duplicate(divisor, float(int(width)), 8);
  PipeBarrier<PIPE_V>();
  if (offset) Adds(gamma, gamma, 1.f, width);
  for (unsigned row = GetBlockIdx() * batch; row < rows; row += GetBlockNum() * batch) {
    const unsigned count = rows - row < batch ? rows - row : batch;
    const unsigned n = count * width;
    auto in = iq.AllocTensor<bfloat16_t>();
    DataCopy(in, x[row * width], n);
    DataCopy(in[span], s[row * width], n);
    iq.EnQue(in);
    auto out = oq.AllocTensor<bfloat16_t>();
    auto inv = out[2 * span].ReinterpretCast<float>();
    in = iq.DeQue<bfloat16_t>();
    Cast(u, in, RoundMode::CAST_NONE, n);
    Cast(tmp, in[span], RoundMode::CAST_NONE, n);
    iq.FreeTensor(in);
    PipeBarrier<PIPE_V>();
    Add(u, u, tmp, n);
    PipeBarrier<PIPE_V>();
    // The statistic and normalized value both consume the saved BF16 sum.
    Cast(out[span], u, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(u, out[span], RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp, u, u, n);
    PipeBarrier<PIPE_V>();
    if (grouped) {
      // A partial row occupies at most ceil(groups / 8) blocks. For
      // widths such as 1152, align individual rows without reducing padding.
      const unsigned stride = (groups + 7) / 8;
      if (groups % 8 == 0) {
        WholeReduceSum(partial, tmp, 64, groups * count, 1, 1, 8);
      } else {
        for (unsigned i = 0; i < count; ++i)
          WholeReduceSum(partial[i * stride * 8], tmp[i * width], 64, groups, 1, 1, 8);
      }
      PipeBarrier<PIPE_V>();
      WholeReduceSum(ss, partial, groups, count, 1, 1, stride);
    } else {
      ReduceSum(ss, tmp, partial, width);
    }
    PipeBarrier<PIPE_V>();
    // A rounded reciprocal can change the final BF16 result.
    Div(ss, ss, divisor, count);
    PipeBarrier<PIPE_V>();
    Adds(ss, ss, eps, count);
    PipeBarrier<PIPE_V>();
    Sqrt(ss, ss, count);
    PipeBarrier<PIPE_V>();
    Div(inv, ones, ss, count);
    PipeBarrier<PIPE_V>();
    Brcb(scales, inv, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    for (unsigned i = 0; i < count; ++i)
      Mul(u[i * width], u[i * width], scales[i * 8], 64, groups,
          BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    if (!offset) {
      Cast(out, u, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(u, out, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
    }
    for (unsigned i = 0; i < count; ++i)
      Mul(u[i * width], u[i * width], gamma, width);
    PipeBarrier<PIPE_V>();
    Cast(out, u, RoundMode::CAST_RINT, n);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(sum[row * width], out[span], n);
    DataCopy(y[row * width], out, n);
    DataCopyExtParams bytes{1, count * 4, 0, 0, 0};
    DataCopyPad(r[row], out[2 * span].ReinterpretCast<float>(), bytes);
    oq.FreeTensor(out);
  }
}
#else
#include "../../launch.h"
#include <acl/acl.h>
#include <infini/ops/contracts/residual_rms_norm.h>
#include "aclrtlaunch_infini_residual_stats.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;

struct Rows final : sdk::Implementation<contracts::ResidualRmsNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    const auto width = a.x.size(1);
    if (!active(c) || width % 128 || width > 5120 || a.x.size(0) > 1024 ||
        !all_dense({&a.x, &a.skip, &a.w, &a.sum, &a.y, &a.r}))
      return Support::No("Ascend910B2C residual RMSNorm needs dense rows, L <= 1024, C <= 5120 divisible by 128");
    // CANN 9.1 also returns valid IDs and capture info for foreign streams.
    // Only query the overflow switch for context validation, never change it.
    std::uint32_t ignored = 0;
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    int32_t id = -1;
    if (aclrtGetStreamOverflowSwitch(c.stream, &ignored) != ACL_SUCCESS ||
        aclmdlRICaptureGetInfo(c.stream, &status, &graph) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE ||
        aclrtStreamGetId(c.stream, &id) != ACL_SUCCESS || id < 0)
      return Support::No("Residual RMSNorm requires a non-capturing stream in the current context");
    return Support::Yes();
  }

  Rows(const Context &c, const Args &, const Attrs &) : stream(c.stream) {
    check(aclrtGetCurrentContext(&owner));
    check(aclrtStreamGetId(stream, &stream_id));
    if (!owner || stream_id < 0) throw std::invalid_argument("Residual RMSNorm needs an active CANN context");
  }

  Support binding_support(const Context &c) const override {
    aclrtContext current = nullptr;
    int32_t id = -1;
    if (c.stream != stream || aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner ||
        aclrtStreamGetId(stream, &id) != ACL_SUCCESS || id != stream_id)
      return Support::No("Residual RMSNorm needs its preparing stream and CANN context");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_residual_stats(40, static_cast<aclrtStream>(c.stream),
        ptr(a.x), ptr(a.skip), ptr(a.w), ptr(a.sum), ptr(a.y), ptr(a.r),
        a.x.size(0), a.x.size(1), v.eps, v.mode));
  }

  void *stream;
  aclrtContext owner = nullptr;
  int32_t stream_id = -1;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
