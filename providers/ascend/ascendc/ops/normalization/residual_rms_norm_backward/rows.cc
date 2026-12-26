#ifdef INFINIOPS_ASCEND_KERNEL
// Each AIV handles a consecutive range of whole rows. Broadcast the saved
// inverse RMS once per row and keep both it and the projection in vector UB.
extern "C" __global__ __aicore__ void infini_residual_backward(
    GM_ADDR grad, GM_ADDR input, GM_ADDR weight, GM_ADDR stat, GM_ADDR output,
    GM_ADDR residual, GM_ADDR other, GM_ADDR partial, unsigned rows, unsigned width,
    unsigned parts, unsigned offset, unsigned need_dw, unsigned add_skip) {
  using namespace AscendC;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  // A vector launch can expose more AIV indices than logical partitions.
  // Bound both the row ranges and the partial buffer by the host allocation.
  const unsigned part = GetBlockIdx();
  if (part >= parts) return;
  GlobalTensor<bfloat16_t> dy, x, w, dx, dsum, dskip;
  GlobalTensor<float> r, sums;
  dy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(grad));
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stat));
  dx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
  dskip.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(other));
  if (add_skip) dsum.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual));
  if (need_dw) sums.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));

  const unsigned first = rows * part / parts;
  const unsigned end = rows * (part + 1) / parts;
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 1> oq, pq;
  TBuf<QuePosition::VECCALC> work;
  // At most 32 rows per part. Keep the next input in flight while
  // computing the projection. The largest configuration uses 196096 B.
  pipe.InitBuffer(iq, 2, (2 + add_skip) * width * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, width * sizeof(bfloat16_t));
  pipe.InitBuffer(pq, 1, width * sizeof(float));
  pipe.InitBuffer(work, (5 * width + 384) * sizeof(float));
  auto gamma = work.Get<float>();
  auto u = gamma[width], g = u[width], p = g[width], tmp = p[width];
  auto inv = tmp[width], dot = inv[256], divisor = dot[8], scale = dot[64];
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
  Duplicate(divisor, float(int(width)), 8);

  BinaryRepeatParams broadcast(1, 1, 0, 8, 8, 0);
  auto head = iq.AllocTensor<bfloat16_t>();
  DataCopy(head, x[first * width], width);
  DataCopy(head[width], dy[first * width], width);
  if (add_skip) DataCopy(head[2 * width], dsum[first * width], width);
  iq.EnQue(head);
  for (unsigned i = first; i < end; ++i) {
    if (i + 1 < end) {
      auto next = iq.AllocTensor<bfloat16_t>();
      DataCopy(next, x[(i + 1) * width], width);
      DataCopy(next[width], dy[(i + 1) * width], width);
      if (add_skip) DataCopy(next[2 * width], dsum[(i + 1) * width], width);
      iq.EnQue(next);
    }
    auto in = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<bfloat16_t>();
    auto ri = inv[(i - first) * 8];
    Cast(u, in, RoundMode::CAST_NONE, width);
    Cast(g, in[width], RoundMode::CAST_NONE, width);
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
    Div(dot, dot, divisor, 1);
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
    // Add the gradient of the second consumer only after rounding dx.
    if (add_skip) {
      Cast(g, in[2 * width], RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      Cast(p, out, RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      Add(p, p, g, width);
      PipeBarrier<PIPE_V>();
      Cast(out, p, RoundMode::CAST_RINT, width);
    }
    iq.FreeTensor(in);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(dx[i * width], out, width);
    DataCopy(dskip[i * width], out, width);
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
extern "C" __global__ __aicore__ void infini_residual_dw(
    GM_ADDR partial, GM_ADDR result, unsigned width, unsigned parts) {
  using namespace AscendC;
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
#else
#include "../../launch.h"
#include <acl/acl.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include "aclrtlaunch_infini_residual_backward.h"
#include "aclrtlaunch_infini_residual_dw.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;

struct Rows final : sdk::Implementation<contracts::ResidualRmsNormBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    const auto width = a.sum.size(1);
    if (!active(c) || width % 128 || width > 5120 || a.sum.size(0) > 1024 ||
        !all_dense({&a.dy, a.dsum ? &*a.dsum : nullptr, &a.sum, &a.w, &a.r,
                    &a.dx, &a.dskip, a.dw ? &*a.dw : nullptr}))
      return Support::No("Ascend910B2C residual RMSNorm backward needs dense rows, L <= 1024, C <= 5120 divisible by 128");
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

  Rows(const Context &c, const Args &a, const Attrs &) : stream(c.stream) {
    check(aclrtGetCurrentContext(&owner));
    check(aclrtStreamGetId(stream, &stream_id));
    if (!owner || stream_id < 0) throw std::invalid_argument("Residual RMSNorm backward needs an active CANN context");
    // Mirror the 32-part RMS gradient tree and avoid empty parts for short inputs.
    while (parts < 32 && 2 * parts <= a.sum.size(0)) parts *= 2;
    bytes = a.dw ? parts * a.sum.size(1) * sizeof(float) : 0;
  }

  std::size_t workspace_size_in_bytes() const override { return bytes; }

  Support binding_support(const Context &c) const override {
    aclrtContext current = nullptr;
    int32_t id = -1;
    if (c.stream != stream || aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner ||
        aclrtStreamGetId(stream, &id) != ACL_SUCCESS || id != stream_id)
      return Support::No("Residual RMSNorm backward needs its preparing stream and CANN context");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (bytes) {
      const auto begin = reinterpret_cast<std::uintptr_t>(c.workspace);
      if (begin % 32 || begin > UINTPTR_MAX - bytes)
        throw std::invalid_argument("Residual RMSNorm backward needs aligned workspace");
      for (const Tensor *t : {&a.dy, a.dsum ? &*a.dsum : nullptr, &a.sum, &a.w,
                              &a.r, &a.dx, &a.dskip, &*a.dw}) {
        if (!t) continue;
        const auto p = reinterpret_cast<std::uintptr_t>(t->data());
        if (p < begin + bytes && begin < p + t->numel() * t->element_size())
          throw std::invalid_argument("Residual RMSNorm backward workspace overlaps a tensor");
      }
    }
    const auto s = static_cast<aclrtStream>(c.stream);
    const unsigned width = a.sum.size(1);
    check(aclrtlaunch_infini_residual_backward(parts, s, ptr(a.dy), ptr(a.sum), ptr(a.w),
        ptr(a.r), ptr(a.dx), a.dsum ? ptr(*a.dsum) : nullptr, ptr(a.dskip),
        bytes ? c.workspace : nullptr, a.sum.size(0), width, parts, v.mode,
        a.dw.has_value(), a.dsum.has_value()));
    if (a.dw)
      check(aclrtlaunch_infini_residual_dw(width / 128, s, c.workspace, ptr(*a.dw), width, parts));
  }

  void *stream;
  aclrtContext owner = nullptr;
  int32_t stream_id = -1;
  unsigned parts = 1;
  std::size_t bytes;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
