#include "kernel.h"
#ifdef INFINIOPS_ATEN_ASCENDC
#include "npu_rms.h"
#include "npu_rotate.h"
#include "npu_normgate.h"
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/norms.h"
#include <climits>
#endif
#include <ATen/core/dispatch/Dispatcher.h>
#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_gate.h>
#include <infini/ops/contracts/rms_norm_gate_backward.h>
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/ops/contracts/rms_norm_backward.h>

namespace infini::ops::aten_ops {
namespace {

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
// The kernels accept packed rows (including interleaved Q/gate slices)
// and dense auxiliary buffers. Irregular views use the ATen path below.
bool can_fuse(const Tensor &x, const Tensor &w, const Tensor &r, const Tensor &out,
              const Tensor *dy = nullptr, const Tensor *dw = nullptr) {
  const auto width = x.size(-1), rows = x.numel() / width;
  const auto pitch = x.stride(-2);
#ifdef INFINIOPS_ATEN_BANG
  if (width % 128 != 0 || rows < 64) return false;
  if (rows > 4096 && !(x.ndim() == 3 && width <= 256 &&
                       x.size(1) * width <= 6144 && x.size(1) <= 32 &&
                       rows <= 16384)) return false;
#endif
  return width >= 128 && width <= 5120 && width % 32 == 0 && rows <= 65535 * 256 &&
         x.stride(-1) == 1 && pitch >= width && pitch <= INT_MAX / rows &&
         (x.ndim() == 2 || x.stride(0) == x.size(1) * pitch) &&
         w.IsContiguous() && r.IsContiguous() && out.IsContiguous() &&
         (!dy || dy->IsContiguous()) && (!dw || dw->IsContiguous());
}

const Tensor *optional(const std::optional<Tensor> &t) { return t ? &*t : nullptr; }
using Bits = unsigned short;
const Bits *read_bf(const Tensor &x) { return static_cast<const Bits *>(x.data()); }
Bits *write_bf(const Tensor &x) { return const_cast<Bits *>(read_bf(x)); }

gpu::RmsRows make_rows(const Tensor &x, const Tensor &w, const Tensor &r, const Tensor &out,
                       float eps, bool offset, const Tensor *dy = nullptr, const Tensor *dw = nullptr) {
  return {int(x.numel() / x.size(-1)), int(x.size(-1)), int(x.stride(-2)), offset, eps,
          read_bf(x), read_bf(w), static_cast<float *>(const_cast<void *>(r.data())), write_bf(out),
          dy ? read_bf(*dy) : nullptr, dw ? write_bf(*dw) : nullptr};
}

void execute_rows(const gpu::RmsRows &a, const Tensor &r) {
#ifdef INFINIOPS_ATEN_BANG
  const int parts = a.dw ? 64 : 1;
#else
  const int parts = a.parts();
#endif
  if (parts == 1) return gpu::rms(a, nullptr);
  auto temp = at::empty({parts, a.width}, view(r).options());
  gpu::rms(a, temp.data_ptr<float>());
}

void execute_rope(gpu::RmsRows a, const Tensor &r, const Tensor &cos, const Tensor &sin) {
  a.heads = int(r.size(1));
  a.rotary = int(cos.size(1));
  a.cosine = read_bf(cos);
  a.sine = read_bf(sin);
  execute_rows(a, r);
}
#endif

// Keep an intermediate only when the next stage (RoPE or gate) consumes it.
// For direct outputs use copy_ as the last conversion, including FP32 -> BF16.
at::Tensor write_result(at::Tensor dst, const at::Tensor &src) {
  if (dst.defined()) return dst.copy_(src);
  return src.to(at::kBFloat16);
}

// STD rounds the normalized activation before the affine transform.
// OFFSET adds one to the weight in FP32 and rounds only the final result.
at::Tensor normalize(const at::Tensor &x, const Tensor &weight, const Tensor &saved,
                     float eps, bool offset, at::Tensor dst = {}) {
  const auto w = view(weight);
  auto stat = view(saved).unsqueeze(-1);
  auto finish = [&](at::Tensor u) -> at::Tensor {
    if (offset) return write_result(dst, u);
    if (dst.defined()) return at::mul_out(dst, u, w);
    return u.mul_(w);
  };
  if (backend() == Device::Type::kAscend && x.size(-1) % 128 == 0) {
    // Unit gamma preserves the STD BF16 boundary. Pack a sliced Q only
    // when necessary, without packing its unused gate lanes.
    static const auto rms = c10::Dispatcher::singleton().findSchema({"npu::npu_rms_norm", ""});
    if (rms) {
      auto gamma = offset ? w.to(at::kFloat).add_(1) : at::ones_like(w);
      std::vector<c10::IValue> args{x.contiguous(), gamma, double(eps)};
      rms->callBoxed(&args);
      stat.copy_(args[1].toTensor());
      return finish(args[0].toTensor());
    }
  }
#if __has_include(<ATen/ops/_fused_rms_norm_cuda_dispatch.h>)
  if (x.is_cuda() && x.size(-1) % 8 == 0) {
    // Match the two different rounding paths with one fused reduction.
    std::optional<at::Tensor> gamma;
    if (offset) gamma = w.to(at::kFloat).add_(1);
    auto [y, r] = at::_fused_rms_norm(offset ? x.to(at::kFloat) : x, {w.numel()}, gamma, eps);
    stat.copy_(r.view_as(stat));
    return finish(y);
  }
#endif
  auto u = x.to(at::kFloat);
  at::mean_out(stat, u.square(), {-1}, true);
  stat.add_(eps).rsqrt_();
  u.mul_(stat);
  if (offset) return finish(u.mul_(w.to(at::kFloat).add_(1)));
  return finish(u.to(at::kBFloat16));
}

void normalize_backward(at::Tensor dst, const at::Tensor &dy, const Tensor &input,
                        const Tensor &weight, const Tensor &saved,
                        const std::optional<Tensor> &dw, bool offset,
                        const at::Tensor &normalized = {}) {
  const auto r = view(saved).unsqueeze(-1);
  const auto w = view(weight), x = view(input);
  const auto gamma = offset ? w.to(at::kFloat).add_(1) : w;
  // The native dgamma uses unrounded u. Only OFFSET permits this, and
  // STD dx must use the BF16 product dy*w before the FP32 projection.
  auto grad = offset ? dy : dy * w;
  if (backend() == Device::Type::kAscend && (offset || !dw) && w.numel() % 128 == 0) {
    static const auto rms = c10::Dispatcher::singleton().findSchema({"npu::npu_rms_norm_backward", ""});
    if (rms) {
      std::vector<c10::IValue> args{grad.contiguous(), x.contiguous(),
                                   offset ? gamma : at::ones_like(w), r.contiguous()};
      rms->callBoxed(&args);
      dst.copy_(args[0].toTensor());
      if (dw) view(*dw).copy_(args[1].toTensor());
      return;
    }
  }
#if __has_include(<ATen/ops/_fused_rms_norm_backward_cuda_dispatch.h>)
  if (x.is_cuda() && (offset || !dw) && w.numel() % 8 == 0) {
    auto [dx, dg] = at::_fused_rms_norm_backward(
        grad.to(at::kFloat), x.to(at::kFloat), {w.numel()}, r.contiguous(),
        offset ? gamma : at::ones_like(gamma, at::kFloat), {true, bool(dw)});
    dst.copy_(dx);
    if (dw) view(*dw).copy_(dg);
    return;
  }
#endif
  const auto u = normalized.defined() ? normalized : x.to(at::kFloat).mul_(r);
  if (dw) {
    auto prod = dy.to(at::kFloat);
    prod.mul_(offset ? u : u.to(at::kBFloat16));
    view(*dw).copy_(at::sum(prod.reshape({-1, w.numel()}), at::IntArrayRef{0}));
  }
  auto p = grad.to(at::kFloat);
  if (offset) p.mul_(gamma);
  const auto projection = at::mean(p * u, {-1}, true);
  dst.copy_(p.addcmul_(projection, u, -1).mul_(r));
}

// Tables are expanded to R (not R/2). For the adjoint, multiply by sin
// before rotating, even when the two halves of the table differ.
at::Tensor rotate(at::Tensor value, const at::Tensor &cos, const at::Tensor &sin, bool adjoint) {
#ifdef INFINIOPS_ATEN_ASCENDC
  if (auto y = npu_rotate(value, cos, sin, adjoint); y.defined()) return y;
#endif
  const auto width = cos.size(-1), half = width / 2;
  auto x = value.narrow(-1, 0, width);
  auto result = x * cos;
  if (adjoint) {
    const auto scaled = x * sin;
    result.narrow(-1, 0, half).add_(scaled.narrow(-1, half, half));
    result.narrow(-1, half, half).sub_(scaled.narrow(-1, 0, half));
  } else {
    result.narrow(-1, 0, half).sub_(x.narrow(-1, half, half) * sin.narrow(-1, 0, half));
    result.narrow(-1, half, half).add_(x.narrow(-1, 0, half) * sin.narrow(-1, half, half));
  }
  if (width == value.size(-1)) return result;
  // The backward input belongs to the caller. Forward value is temporary.
  if (adjoint) value = value.clone();
  value.narrow(-1, 0, width).copy_(result);
  return value;
}

struct Rms : Kernel<contracts::RmsNormWithStats> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (can_fuse(a.x, a.w, a.r, a.y))
      return execute_rows(make_rows(a.x, a.w, a.r, a.y, v.eps, v.mode), a.r);
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_rms(a.x, a.w, a.y, a.r, v.eps, v.mode)) return;
#endif
    normalize(view(a.x), a.w, a.r, v.eps, v.mode, view(a.y));
  }
};

struct RmsBackward : Kernel<contracts::RmsNormBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    auto dw = optional(a.dw);
    if (can_fuse(a.x, a.w, a.r, a.dx, &a.dy, dw))
      return execute_rows(make_rows(a.x, a.w, a.r, a.dx, 0.f, v.mode, &a.dy, dw), a.r);
#endif
    normalize_backward(view(a.dx), view(a.dy), a.x, a.w, a.r, a.dw, v.mode);
  }
};

#ifdef INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD
// Preserve the ordinary ATen provider, including its reduction order. This
// explicit variant uses the same ATen fallback outside the bounded row path.
struct RmsBackwardRows final : Kernel<contracts::RmsNormBackward> {
  static Support supports(const Context &ctx, const Args &, const Attrs &) {
    return check_context(ctx);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (auto status = check_context(ctx); !status)
      throw std::runtime_error(status.reason);
    c10::OptionalStreamGuard stream;
    if (ctx.stream) bind_stream(stream, ctx.stream, ctx.device.index());
    at::NoGradGuard guard;
    c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::autocast_dispatch_keyset);
    try {
      if (!npu_rms_backward(a.dy, a.x, a.w, a.r, a.dx, a.dw, v.mode))
        RmsBackward::run(a, v);
    } catch (...) {
      if (ctx.stream) flush_submissions();
      throw;
    }
    if (ctx.stream) flush_submissions();
  }
};
#endif

struct Residual : Kernel<contracts::ResidualRmsNorm> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (can_fuse(a.x, a.w, a.r, a.y) && a.skip.IsContiguous() && a.sum.IsContiguous()) {
      auto rows = make_rows(a.x, a.w, a.r, a.y, v.eps, v.mode);
      rows.residual = read_bf(a.skip);
      rows.sum = write_bf(a.sum);
      return execute_rows(rows, a.r);
    }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_rms(a.x, a.w, a.y, a.r, v.eps, v.mode, &a.skip, &a.sum)) return;
#endif
    auto sum = view(a.sum);
    at::add_out(sum, view(a.x), view(a.skip));
    normalize(sum, a.w, a.r, v.eps, v.mode, view(a.y));
  }
};

struct ResidualBackward : Kernel<contracts::ResidualRmsNormBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    auto dw = optional(a.dw);
    if (can_fuse(a.sum, a.w, a.r, a.dx, &a.dy, dw) && a.dskip.IsContiguous() &&
        (!a.dsum || a.dsum->IsContiguous())) {
      auto rows = make_rows(a.sum, a.w, a.r, a.dx, 0.f, v.mode, &a.dy, dw);
      rows.residual = a.dsum ? read_bf(*a.dsum) : nullptr;
      rows.sum = write_bf(a.dskip);
      return execute_rows(rows, a.r);
    }
#endif
    auto ds = view(a.dx);
    normalize_backward(ds, view(a.dy), a.sum, a.w, a.r, a.dw, v.mode);
    if (a.dsum) ds.add_(view(*a.dsum));
    view(a.dskip).copy_(ds);
  }
};

struct QkRope : Kernel<contracts::QkRmsRope> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.cos.IsContiguous() && a.sin.IsContiguous() &&
#ifdef INFINIOPS_ATEN_BANG
        a.cos.size(1) % 64 == 0 &&
#endif
        can_fuse(a.q, a.wq, a.rq, a.qo) && can_fuse(a.k, a.wk, a.rk, a.ko)) {
      execute_rope(make_rows(a.q, a.wq, a.rq, a.qo, v.eps, v.mode), a.rq, a.cos, a.sin);
      execute_rope(make_rows(a.k, a.wk, a.rk, a.ko, v.eps, v.mode), a.rk, a.cos, a.sin);
      return;
    }
#endif
    const auto c = view(a.cos).unsqueeze(1), s = view(a.sin).unsqueeze(1);
    view(a.qo).copy_(rotate(normalize(view(a.q), a.wq, a.rq, v.eps, v.mode), c, s, false));
    view(a.ko).copy_(rotate(normalize(view(a.k), a.wk, a.rk, v.eps, v.mode), c, s, false));
  }
};

struct QkRopeBackward : Kernel<contracts::QkRmsRopeBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    auto dwq = optional(a.dwq), dwk = optional(a.dwk);
    if (a.cos.IsContiguous() && a.sin.IsContiguous() &&
#ifdef INFINIOPS_ATEN_BANG
        a.cos.size(1) % 64 == 0 &&
#endif
        can_fuse(a.q, a.wq, a.rq, a.dq, &a.dqo, dwq) && can_fuse(a.k, a.wk, a.rk, a.dk, &a.dko, dwk)) {
      execute_rope(make_rows(a.q, a.wq, a.rq, a.dq, 0.f, v.mode, &a.dqo, dwq), a.rq, a.cos, a.sin);
      execute_rope(make_rows(a.k, a.wk, a.rk, a.dk, 0.f, v.mode, &a.dko, dwk), a.rk, a.cos, a.sin);
      return;
    }
#endif
    const auto c = view(a.cos).unsqueeze(1), s = view(a.sin).unsqueeze(1);
    normalize_backward(view(a.dq), rotate(view(a.dqo), c, s, true), a.q, a.wq, a.rq, a.dwq, v.mode);
    normalize_backward(view(a.dk), rotate(view(a.dko), c, s, true), a.k, a.wk, a.rk, a.dwk, v.mode);
  }
};

struct RmsGate : Kernel<contracts::RmsNormGate> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.x.size(1) == 128 && can_fuse(a.x, a.w, a.r, a.y) && a.z.IsContiguous()) {
      auto rows = make_rows(a.x, a.w, a.r, a.y, v.eps, false);
      rows.gate = read_bf(a.z);
      return execute_rows(rows, a.r);
    }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_norm_gate(a.x, a.w, a.z, a.r, a.y, v.eps)) return;
#endif
    const auto h = normalize(view(a.x), a.w, a.r, v.eps, false);
    view(a.y).copy_(at::silu(view(a.z).to(at::kFloat)).mul_(h));
  }
};

struct RmsGateBackward : Kernel<contracts::RmsNormGateBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    auto dw = optional(a.dw);
    if (a.x.size(1) == 128 && can_fuse(a.x, a.w, a.r, a.dx, &a.dy, dw) && a.z.IsContiguous() && a.dz.IsContiguous()) {
      auto rows = make_rows(a.x, a.w, a.r, a.dx, 0.f, false, &a.dy, dw);
      rows.gate = read_bf(a.z);
      rows.dgate = write_bf(a.dz);
      return execute_rows(rows, a.r);
    }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_norm_gate(a.x, a.w, a.z, a.r, a.dx, 0.f, &a.dy, &a.dz,
                      a.dw ? &*a.dw : nullptr)) return;
#endif
    const auto u = view(a.x).to(at::kFloat).mul_(view(a.r).unsqueeze(-1));
    const auto h = u.to(at::kBFloat16).mul_(view(a.w));
    const auto z = view(a.z).to(at::kFloat), dy = view(a.dy);
    view(a.dz).copy_(at::silu_backward(dy.to(at::kFloat).mul_(h), z));
    const auto dh = at::silu(z).mul_(dy).to(at::kBFloat16);
    normalize_backward(view(a.dx), dh, a.x, a.w, a.r, a.dw, false, u);
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenNorms {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenNorms::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<Rms>(r);
  bind<RmsBackward>(r);
#ifdef INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD
  auto rows = infini::ops::sdk::source::make_provider<RmsBackwardRows>(
      "aten.ascend.rms_norm_backward.rows");
  rows.device = backend();
  r.add_variant(std::move(rows));
#endif
  bind<Residual>(r);
  bind<ResidualBackward>(r);
  bind<QkRope>(r);
  bind<QkRopeBackward>(r);
  bind<RmsGate>(r);
  bind<RmsGateBackward>(r);
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenNorms)
