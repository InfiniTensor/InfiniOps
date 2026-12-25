#include "kernel.h"
#include <algorithm>
#include <vector>
#ifdef INFINIOPS_ATEN_ASCENDC
#include "npu_gate.h"
#include "npu_decay.h"
#include "npu_depthwise.h"
extern "C" void launch_npu_quick_gelu(void *, unsigned char *, unsigned char *,
    unsigned char *, unsigned char *, unsigned char *, unsigned, unsigned);
extern "C" void launch_npu_bias_copy(void *, unsigned char *, unsigned char *,
    unsigned char *, unsigned char *, unsigned, unsigned);
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/gates.h"
#include "gpu/sequence.h"
#include "gpu/vision.h"
#include <climits>
#endif
#include <infini/ops/contracts/bias_activation.h>
#include <infini/ops/contracts/bias_activation_backward.h>
#include <infini/ops/contracts/causal_depthwise_silu.h>
#include <infini/ops/contracts/causal_depthwise_silu_backward.h>
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <infini/ops/contracts/gated_delta_gating.h>
#include <infini/ops/contracts/gated_delta_gating_backward.h>
#include <infini/ops/contracts/sigmoid_gate_mul.h>
#include <infini/ops/contracts/sigmoid_gate_mul_backward.h>

namespace infini::ops::aten_ops {
namespace {

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
// Cover separate and packed projections. Preserve the generic path for
// transposes, non-uniform pitches and non-contiguous gradient buffers.
bool fused_gate(int kind, const Tensor &gate, const Tensor &up, const Tensor &y,
                const Tensor *dy = nullptr, const Tensor *dup = nullptr) {
  if (!y.IsContiguous() || (dy && (!dy->IsContiguous() || !dup->IsContiguous())) ||
      gate.numel() > INT_MAX || gate.numel() < 4096) return false;
  const auto width = gate.size(-1);
  const auto rows = gate.numel() / width;
#ifdef INFINIOPS_ATEN_BANG
  // Large gates are bandwidth-bound on MLU. Prefer the library path.
  if (kind == 1 || width % 64 != 0 || width > 65536 || gate.numel() > (3 << 20)) return false;
#endif
  auto compatible = [&](const Tensor &x) {
    const auto pitch = x.stride(-2);
    return x.stride(-1) == 1 && pitch >= width && pitch <= INT_MAX / rows &&
           (x.ndim() == 2 || x.stride(0) == x.size(1) * pitch);
  };
  if (!compatible(gate) || !compatible(up)) return false;
  gpu::gate(kind, rows, width, gate.stride(-2), up.stride(-2), gate.data(), up.data(),
            dy ? dy->data() : nullptr, const_cast<void *>(y.data()),
            dup ? const_cast<void *>(dup->data()) : nullptr);
  return true;
}
#endif

// torch_npu 2.11 implements the functional backward on device, while its
// out overload dispatches to the host. Keep other devices' direct writes.
void gelu_grad(at::Tensor &out, const at::Tensor &dy, const at::Tensor &x,
               const char *approximate) {
  if (backend() == Device::Type::kAscend)
    out.copy_(at::gelu_backward(dy, x, approximate));
  else
    at::gelu_backward_out(out, dy, x, approximate);
}

struct Gated : Kernel<contracts::GatedActivation> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (!v.act && npu_gate(false, a.gate, a.up, a.y)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_gate(v.act, a.gate, a.up, a.y)) return;
#endif
    const auto gate = view(a.gate);
    auto y = view(a.y);
    // Use the result buffer for the required BF16 intermediate.
    if (v.act) at::gelu_out(y, gate, "tanh");
    else at::silu_out(y, gate);
    y.mul_(view(a.up));
  }
};

struct GatedBackward : Kernel<contracts::GatedActivationBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (!v.act && npu_gate(false, a.gate, a.up, a.dgate, &a.dy, &a.dup)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_gate(v.act, a.gate, a.up, a.dgate, &a.dy, &a.dup)) return;
#endif
    const auto dy = view(a.dy), gate = view(a.gate);
    auto dgate = view(a.dgate), dup = view(a.dup);
    const auto da = dy * view(a.up);
    if (v.act) {
      gelu_grad(dgate, da, gate, "tanh");
      at::gelu_out(dup, gate, "tanh");
    } else {
      at::silu_backward_out(dgate, da, gate);
      at::silu_out(dup, gate);
    }
    dup.mul_(dy);
  }
};

struct SigmoidGate : Kernel<contracts::SigmoidGateMul> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_gate(true, a.gate, a.x, a.y)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_gate(2, a.gate, a.x, a.y)) return;
#endif
    auto y = view(a.y);
    at::sigmoid_out(y, view(a.gate));
    y.mul_(view(a.x));
  }
};

struct SigmoidGateBackward : Kernel<contracts::SigmoidGateMulBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_gate(true, a.gate, a.x, a.dgate, &a.dy, &a.dx)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_gate(2, a.gate, a.x, a.dgate, &a.dy, &a.dx)) return;
#endif
    const auto s = at::sigmoid(view(a.gate)), dy = view(a.dy);
    auto dx = view(a.dx), dgate = view(a.dgate);
    at::mul_out(dx, dy, s);
    at::sigmoid_backward_out(dgate, dy * view(a.x), s);
  }
};

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
const gpu::Raw *input(const Tensor &t) { return static_cast<const gpu::Raw *>(t.data()); }
gpu::Raw *output(const Tensor &t) { return const_cast<gpu::Raw *>(input(t)); }

template<bool Backward, class A, class V>
bool fused_decay(const A &a, const V &v) {
  if (!a.a.IsContiguous() || !a.b0.IsContiguous() || !a.dt_bias.IsContiguous() ||
      !a.a_log.IsContiguous() || a.a.numel() > INT_MAX || a.a.size(1) > 4096) return false;
#ifdef INFINIOPS_ATEN_BANG
  if (a.a.size(1) < 64 || a.a.size(1) > 256 || a.a.size(2) % 16 ||
      a.a.size(2) > 128 || v.softplus_beta != 1 || v.threshold != 20) return false;
#endif
  gpu::DeltaGateArgs args{};
  args.tokens = a.a.size(1);
  args.heads = a.a.size(2);
  args.beta = v.softplus_beta;
  args.threshold = v.threshold;
  args.a = input(a.a);
  args.b = input(a.b0);
  args.bias = input(a.dt_bias);
  args.log_weight = input(a.a_log);
  if constexpr (Backward) {
    if (!a.dg.IsContiguous() || !a.dbeta.IsContiguous() || !a.da.IsContiguous() ||
        !a.db0.IsContiguous() || (a.da_log && !a.da_log->IsContiguous()) ||
        (a.ddt_bias && !a.ddt_bias->IsContiguous())) return false;
    args.dg = static_cast<const float *>(a.dg.data());
    args.dbeta = static_cast<const float *>(a.dbeta.data());
    args.da = output(a.da);
    args.db = output(a.db0);
    if (a.da_log) args.dlog = output(*a.da_log);
    if (a.ddt_bias) args.dbias = output(*a.ddt_bias);
  } else {
    if (!a.g.IsContiguous() || !a.beta.IsContiguous()) return false;
    args.decay = static_cast<float *>(const_cast<void *>(a.g.data()));
    args.rate = static_cast<float *>(const_cast<void *>(a.beta.data()));
  }
  gpu::delta_gate(args);
  return true;
}

#endif

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
template<bool Backward, class A>
bool fused_conv(const A &a) {
  if (a.x.size(1) > 256 || a.x.size(2) % 32 || a.x.numel() > INT_MAX ||
      !a.w.IsContiguous() || a.x.stride(1) <= 0 || a.x.stride(2) <= 0 ||
      a.x.stride(1) > INT_MAX / (2 * a.x.size(1)) ||
      a.x.stride(2) > INT_MAX / (2 * a.x.size(2))) return false;
  gpu::Convolution args{};
  args.tokens = a.x.size(1);
  args.channels = a.x.size(2);
#ifdef INFINIOPS_ATEN_BANG
  if (args.tokens > 160 || args.channels % 64) return false;
  auto packed = view(a.x).contiguous();
  args.token_stride = args.channels;
  args.channel_stride = 1;
  args.input = static_cast<const gpu::Raw *>(packed.data_ptr());
#else
  args.token_stride = a.x.stride(1);
  args.channel_stride = a.x.stride(2);
  args.input = input(a.x);
#endif
  args.weight = input(a.w);
  if constexpr (Backward) {
    if (!a.dy.IsContiguous() || !a.dx.IsContiguous() || (a.dw && !a.dw->IsContiguous())) return false;
    args.dy = input(a.dy);
    args.output = output(a.dx);
    if (a.dw) args.dw = output(*a.dw);
  } else {
    if (!a.y.IsContiguous()) return false;
    args.output = output(a.y);
  }
  gpu::depthwise(args);
  return true;
}
#endif

struct DeltaGate : Kernel<contracts::GatedDeltaGating> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.a.size(0) == 1 && fused_decay<false>(a, v)) return;
#elif defined(INFINIOPS_ATEN_ASCENDC)
    if (a.a.size(0) == 1 && npu_decay<false>(a, v)) return;
#endif
    const auto z = view(a.a).to(at::kFloat).add_(view(a.dt_bias));
    const auto coeff = view(a.a_log).to(at::kFloat).exp_().neg_();
    auto g = view(a.g);
    at::mul_out(g, at::softplus(z, v.softplus_beta, v.threshold), coeff);
    view(a.beta).copy_(at::sigmoid(view(a.b0)));
  }
};

struct DeltaGateBackward : Kernel<contracts::GatedDeltaGatingBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.a.size(0) == 1 && fused_decay<true>(a, v)) return;
#elif defined(INFINIOPS_ATEN_ASCENDC)
    if (a.a.size(0) == 1 && npu_decay<true>(a, v)) return;
#endif
    const auto z = view(a.a).to(at::kFloat).add_(view(a.dt_bias));
    const auto coeff = view(a.a_log).to(at::kFloat).exp_().neg_();
    const auto scaled = view(a.dg) * coeff;
    const auto dz = at::softplus_backward(scaled, z, v.softplus_beta, v.threshold);
    view(a.da).copy_(dz);
    if (a.ddt_bias) view(*a.ddt_bias).copy_(at::sum(dz, at::IntArrayRef{0, 1}));
    if (a.da_log) {
      const auto da_log = at::softplus(z, v.softplus_beta, v.threshold).mul_(scaled);
      view(*a.da_log).copy_(at::sum(da_log, at::IntArrayRef{0, 1}));
    }
    auto db0 = view(a.db0);
    at::sigmoid_backward_out(db0, view(a.dbeta).to(at::kBFloat16), at::sigmoid(view(a.b0)));
  }
};

// Independent filters. Only the sample range shared by a tap and
// its shifted input participates. No im2col, explicit padding or BCT copy.
at::Tensor depthwise(const at::Tensor &x, const at::Tensor &w, bool adjoint) {
  const auto t = x.size(1);
  auto out = x * w.select(1, w.size(1) - 1);
  for (int64_t lag = 1; lag < w.size(1) && lag < t; ++lag) {
    auto dst = out.narrow(1, adjoint ? 0 : lag, t - lag);
    dst.addcmul_(x.narrow(1, adjoint ? lag : 0, t - lag), w.select(1, w.size(1) - 1 - lag));
  }
  return out;
}

struct Depthwise : Kernel<contracts::CausalDepthwiseSilu> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.x.size(0) == 1 && a.w.size(2) == 4 && fused_conv<false>(a)) return;
#elif defined(INFINIOPS_ATEN_ASCENDC)
    if (a.x.size(0) == 1 && a.w.size(2) == 4 && npu_depthwise<false>(a)) return;
#endif
    const auto w = view(a.w).squeeze(1).to(at::kFloat);
    auto y = view(a.y);
    at::silu_out(y, depthwise(view(a.x).to(at::kFloat), w, false).to(at::kBFloat16));
  }
};

struct DepthwiseBackward : Kernel<contracts::CausalDepthwiseSiluBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.x.size(0) == 1 && a.w.size(2) == 4 && fused_conv<true>(a)) return;
#elif defined(INFINIOPS_ATEN_ASCENDC)
    if (a.x.size(0) == 1 && a.w.size(2) == 4 && npu_depthwise<true>(a)) return;
#endif
    const auto x = view(a.x).to(at::kFloat), w = view(a.w).squeeze(1).to(at::kFloat);
    const auto du = at::silu_backward(view(a.dy), depthwise(x, w, false).to(at::kBFloat16)).to(at::kFloat);
    view(a.dx).copy_(depthwise(du, w, true));
    if (!a.dw) return;
    const auto t = x.size(1);
    auto dw = view(*a.dw).squeeze(1);
    // Stack the reductions once. A separate output copy per tap is
    // especially costly for short filters on asynchronous devices.
    const auto width = w.size(1), active = std::min(width, t);
    std::vector<at::Tensor> taps;
    taps.reserve(active);
    for (int64_t lag = active; lag-- > 0;) {
      auto product = x.narrow(1, 0, t - lag) * du.narrow(1, lag, t - lag);
      taps.push_back(at::sum(product, at::IntArrayRef{0, 1}));
    }
    if (active < width) dw.narrow(1, 0, width - active).zero_();
    dw.narrow(1, width - active, active).copy_(at::stack(taps, 1));
  }
};

struct BiasAct : Kernel<contracts::BiasActivation> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (v.act == 2 && a.pre && a.x.IsContiguous() && a.bias.IsContiguous() &&
        a.y.IsContiguous() && a.pre->IsContiguous() && a.x.size(0) <= 8192 &&
        a.x.size(1) <= 4096 && a.x.size(1) % 16 == 0) {
      auto ptr = [](const at::Tensor &x) { return static_cast<unsigned char *>(x.data_ptr()); };
      launch_npu_quick_gelu(c10_npu::getCurrentNPUStream().stream(), ptr(view(a.x)),
                            ptr(view(a.bias)), ptr(view(a.y)), ptr(view(*a.pre)), nullptr,
                            a.x.size(0), a.x.size(1));
      return;
    }
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (
#ifdef INFINIOPS_ATEN_BANG
        v.act == 2 && a.x.size(1) % 64 == 0 &&
#endif
        a.x.IsContiguous() && a.bias.IsContiguous() && a.y.IsContiguous() &&
        (!a.pre || a.pre->IsContiguous()) &&
        a.x.size(0) <= 65535 && a.x.size(1) <= 65536 && a.x.numel() <= INT_MAX) {
      gpu::bias_activation(a.x.data(), a.bias.data(), output(a.y), a.pre ? output(*a.pre) : nullptr,
                           a.x.size(0), a.x.size(1), v.act);
      return;
    }
#endif
    auto y = view(a.y);
    auto pre = a.pre ? view(*a.pre) : y;
    at::add_out(pre, view(a.x), view(a.bias));
    if (v.act == 2) at::mul_out(y, pre, at::sigmoid(pre * 1.702));
    else at::gelu_out(y, pre, v.act ? "tanh" : "none");
  }
};

struct BiasActBackward : Kernel<contracts::BiasActivationBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_ASCENDC
    const auto rows = a.pre.size(0), width = a.pre.size(1);
    if (v.act == 2 && a.dbias && a.dbias->IsContiguous() && a.dx.IsContiguous() &&
        a.dy.IsContiguous() && a.pre.IsContiguous() && rows >= 128 && rows <= 8192 &&
        width >= 1024 && width <= 4096 && width % 16 == 0) {
      const auto scratch = at::empty({48, int64_t(width)}, view(a.dy).options().dtype(at::kFloat));
      auto ptr = [](const at::Tensor &x) { return static_cast<unsigned char *>(x.data_ptr()); };
      launch_npu_quick_gelu(c10_npu::getCurrentNPUStream().stream(), ptr(view(a.pre)),
                            ptr(view(a.dy)), ptr(view(a.dx)), ptr(scratch), ptr(view(*a.dbias)),
                            rows, width);
      return;
    }
    if (v.act != 2 && a.dbias && a.dbias->IsContiguous() && a.dx.IsContiguous() &&
        a.dy.IsContiguous() && a.pre.IsContiguous() && rows >= 128 && rows <= 8192 &&
        width >= 1024 && width <= 4352 && width % 16 == 0) {
      const auto grad = at::gelu_backward(view(a.dy), view(a.pre), v.act ? "tanh" : "none");
      const auto scratch = at::empty({48, int64_t(width)}, grad.options().dtype(at::kFloat));
      auto ptr = [](const at::Tensor &x) { return static_cast<unsigned char *>(x.data_ptr()); };
      launch_npu_bias_copy(c10_npu::getCurrentNPUStream().stream(), ptr(grad), ptr(view(a.dx)),
                           ptr(scratch), ptr(view(*a.dbias)), rows, width);
      return;
    }
#endif
#ifdef INFINIOPS_ATEN_BANG
    if (v.act == 2 && a.pre.IsContiguous() && a.dy.IsContiguous() && a.dx.IsContiguous() &&
        (!a.dbias || a.dbias->IsContiguous()) && a.pre.size(1) % 64 == 0 &&
        a.pre.size(0) <= 8192 && a.pre.size(1) <= 8192) {
      gpu::bias_gradient(a.dy.data(), a.pre.data(), output(a.dx), a.dbias ? output(*a.dbias) : nullptr,
                         a.pre.size(0), a.pre.size(1), v.act, nullptr);
      return;
    }
#elif defined(INFINIOPS_ATEN_GPU_KERNELS)
    if (a.pre.IsContiguous() && a.dy.IsContiguous() && a.dx.IsContiguous() &&
        (!a.dbias || a.dbias->IsContiguous()) && a.pre.size(1) % 16 == 0 &&
        a.pre.size(0) <= 8192 && a.pre.size(1) <= 8192) {
      auto scratch = a.dbias ? at::empty({(int64_t(a.pre.size(0)) + 127) / 128, int64_t(a.pre.size(1))},
                                         view(a.dy).options().dtype(at::kFloat)) : at::Tensor();
      gpu::bias_gradient(a.dy.data(), a.pre.data(), output(a.dx), a.dbias ? output(*a.dbias) : nullptr,
                         a.pre.size(0), a.pre.size(1), v.act, a.dbias ? scratch.data_ptr<float>() : nullptr);
      return;
    }
#endif
    const auto pre = view(a.pre), dy = view(a.dy);
    auto dx = view(a.dx);
    if (v.act == 2) {
      const auto s = at::sigmoid(pre * 1.702);
      at::add_out(dx, dy * s, at::sigmoid_backward(dy * pre, s).mul_(1.702));
    } else {
      gelu_grad(dx, dy, pre, v.act ? "tanh" : "none");
    }
    if (a.dbias) {
      auto db = view(*a.dbias);
#ifdef INFINIOPS_ATEN_BANG
      // CNNL accumulates BF16 input in FP32 and converts the final reduction
      // directly to the requested dtype without a full-size FP32 copy.
      if (dx.is_contiguous() && db.is_contiguous()) {
        at::sum_out(db, dx, at::IntArrayRef{0}, false);
        return;
      }
#endif
      db.copy_(at::sum(dx, at::IntArrayRef{0}, false, at::kFloat));
    }
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenGates {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenGates::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<Gated>(r);
  bind<GatedBackward>(r);
  bind<SigmoidGate>(r);
  bind<SigmoidGateBackward>(r);
  bind<DeltaGate>(r);
  bind<DeltaGateBackward>(r);
  bind<Depthwise>(r);
  bind<DepthwiseBackward>(r);
  bind<BiasAct>(r);
  bind<BiasActBackward>(r);
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenGates)
