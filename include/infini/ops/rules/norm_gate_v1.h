#pragma once
#include <infini/ops/rules/tensor_layout.h>
#include <cmath>
#include <optional>

namespace infini::ops::rules {
namespace norm_gate {

inline const Tensor *ptr(const std::optional<Tensor> &t) { return t ? &*t : nullptr; }

inline bool positive(float eps) { return std::isfinite(eps) && eps > 0; }
inline bool mode_ok(int64_t mode) { return mode == 0 || mode == 1; }

inline bool data(const Tensor &x, std::size_t rank) {
  if (x.dtype() != DataType::kBFloat16 || x.ndim() != rank) return false;
  for (auto dim : x.shape()) if (!dim) return false;
  return true;
}

inline bool same(const Tensor &x, const Tensor &y) {
  return x.dtype() == y.dtype() && x.shape() == y.shape();
}
inline bool optional_match(const std::optional<Tensor> &x, const Tensor &y) {
  return !x || same(*x, y);
}

inline bool channel(const Tensor &x, const Tensor &w) {
  return w.dtype() == DataType::kBFloat16 && w.ndim() == 1 && w.size(0) == x.size(-1);
}

inline bool rows(const Tensor &x, const Tensor &w, const Tensor &r) {
  return data(x, 2) && channel(x, w) && r.dtype() == DataType::kFloat32 &&
         r.ndim() == 1 && r.size(0) == x.size(0);
}

inline bool heads(const Tensor &x, const Tensor &w, const Tensor &r) {
  return data(x, 3) && channel(x, w) && r.dtype() == DataType::kFloat32 &&
         r.ndim() == 2 && r.size(0) == x.size(0) && r.size(1) == x.size(1);
}

template<class Args, class Attrs>
bool rope(const Args &a, const Attrs &v) {
  if (!positive(v.eps) || !mode_ok(v.mode) || v.rotary_dim < 0 ||
      !heads(a.q, a.wq, a.rq) || !heads(a.k, a.wk, a.rk)) return false;
  const auto d = a.q.size(2);
  const auto width = v.rotary_dim ? static_cast<std::size_t>(v.rotary_dim) : d;
  return a.q.size(0) == a.k.size(0) && d == a.k.size(2) && width <= d && width % 2 == 0 &&
         data(a.cos, 2) && a.cos.size(0) == a.q.size(0) && a.cos.size(1) == width && same(a.cos, a.sin);
}

template<class Args, class Attrs>
bool gates(const Args &a, const Attrs &v, const Tensor &g, const Tensor &beta) {
  return positive(v.softplus_beta) && std::isfinite(v.threshold) &&
         data(a.a, 3) && same(a.a, a.b0) &&
         channel(a.a, a.a_log) && channel(a.a, a.dt_bias) &&
         g.dtype() == DataType::kFloat32 && a.a.shape() == g.shape() && same(g, beta);
}

inline bool convolution(const Tensor &x, const Tensor &w) {
  return data(x, 3) && data(w, 3) &&
         w.size(0) == x.size(-1) && w.size(1) == 1;
}

} // namespace norm_gate

template<unsigned Version, class Args, class Attrs>
Support rms_norm_with_stats(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !mode_ok(v.mode) || !rows(a.x, a.w, a.r) || !same(a.x, a.y))
    return Support::No("RMSNorm requires matching BF16 matrices, FP32 row statistics and a valid mode and epsilon");
  return tensor_layout({&a.x, &a.w}, {&a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support rms_norm_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !mode_ok(v.mode) || !rows(a.x, a.w, a.r) ||
      !same(a.dy, a.x) || !same(a.dx, a.x) || !optional_match(a.dw, a.w))
    return Support::No("invalid RMSNorm backward metadata");
  return tensor_layout({&a.dy, &a.x, &a.w, &a.r}, {&a.dx, ptr(a.dw)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support residual_rms_norm(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !mode_ok(v.mode) || !rows(a.x, a.w, a.r) ||
      !same(a.x, a.skip) || !same(a.x, a.sum) || !same(a.x, a.y))
    return Support::No("invalid residual RMSNorm metadata");
  return tensor_layout({&a.x, &a.skip, &a.w}, {&a.sum, &a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support residual_rms_norm_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !mode_ok(v.mode) || !rows(a.sum, a.w, a.r) || !same(a.dy, a.sum) ||
      !optional_match(a.dsum, a.sum) || !same(a.dx, a.sum) || !same(a.dskip, a.sum) || !optional_match(a.dw, a.w))
    return Support::No("invalid residual RMSNorm gradients");
  return tensor_layout({&a.dy, ptr(a.dsum), &a.sum, &a.w, &a.r}, {&a.dx, &a.dskip, ptr(a.dw)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support qk_rms_rope(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!rope(a, v) || !same(a.q, a.qo) || !same(a.k, a.ko))
    return Support::No("Q/K RMS RoPE requires matching BF16 heads and even rotary width");
  return tensor_layout({&a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin}, {&a.qo, &a.ko, &a.rq, &a.rk}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support qk_rms_rope_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!rope(a, v) || !same(a.q, a.dqo) || !same(a.k, a.dko) || !same(a.q, a.dq) || !same(a.k, a.dk) ||
      !optional_match(a.dwq, a.wq) || !optional_match(a.dwk, a.wk))
    return Support::No("invalid Q/K RMS RoPE gradients or rotary metadata");
  return tensor_layout({&a.dqo, &a.dko, &a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin, &a.rq, &a.rk},
                         {&a.dq, &a.dk, ptr(a.dwq), ptr(a.dwk)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support rms_norm_gate(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !rows(a.x, a.w, a.r) || !same(a.x, a.z) || !same(a.x, a.y))
    return Support::No("gated RMSNorm expects BF16 rows and FP32 statistics");
  return tensor_layout({&a.x, &a.w, &a.z}, {&a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support rms_norm_gate_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !rows(a.x, a.w, a.r) || !same(a.x, a.z) ||
      !same(a.x, a.dy) || !same(a.x, a.dx) || !same(a.x, a.dz) || !optional_match(a.dw, a.w))
    return Support::No("invalid gated RMSNorm gradient metadata");
  return tensor_layout({&a.dy, &a.x, &a.w, &a.z, &a.r}, {&a.dx, ptr(a.dw), &a.dz}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support gated_activation(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.gate, 2) || !same(a.up, a.gate) || !same(a.y, a.gate) || v.act < 0 || v.act > 1)
    return Support::No("gated activation expects BF16 matrices and SiLU or tanh GELU");
  return tensor_layout({&a.gate, &a.up}, {&a.y}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support gated_activation_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.gate, 2) || !same(a.up, a.gate) || !same(a.dy, a.gate) ||
      !same(a.dgate, a.gate) || !same(a.dup, a.gate) || v.act < 0 || v.act > 1)
    return Support::No("invalid gated activation gradients or mode");
  return tensor_layout({&a.dy, &a.gate, &a.up}, {&a.dgate, &a.dup}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support sigmoid_gate_mul(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.x, 3) || !same(a.gate, a.x) || !same(a.y, a.x))
    return Support::No("sigmoid gate expects matching BF16 [T,Q,D] tensors");
  return tensor_layout({&a.x, &a.gate}, {&a.y}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support sigmoid_gate_mul_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.x, 3) || !same(a.gate, a.x) || !same(a.dy, a.x) || !same(a.dx, a.x) || !same(a.dgate, a.x))
    return Support::No("invalid sigmoid gate gradients");
  return tensor_layout({&a.dy, &a.x, &a.gate}, {&a.dx, &a.dgate}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support gated_delta_gating(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!norm_gate::gates(a, v, a.g, a.beta))
    return Support::No("delta gates expect BF16 [N,T,B], FP32 outputs and finite softplus parameters");
  return tensor_layout({&a.a, &a.b0, &a.a_log, &a.dt_bias}, {&a.g, &a.beta}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support gated_delta_gating_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!gates(a, v, a.dg, a.dbeta) || !same(a.da, a.a) || !same(a.db0, a.b0) ||
      !optional_match(a.da_log, a.a_log) || !optional_match(a.ddt_bias, a.dt_bias))
    return Support::No("invalid delta gate gradients");
  return tensor_layout({&a.dg, &a.dbeta, &a.a, &a.b0, &a.a_log, &a.dt_bias},
                         {&a.da, &a.db0, ptr(a.da_log), ptr(a.ddt_bias)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support causal_depthwise_silu(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  if (!norm_gate::convolution(a.x, a.w) || !norm_gate::same(a.y, a.x))
    return Support::No("causal depthwise SiLU requires BF16 [N,T,C] data and [C,1,K] weights");
  return tensor_layout({&a.x, &a.w}, {&a.y}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support causal_depthwise_silu_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!convolution(a.x, a.w) || !same(a.dy, a.x) || !same(a.dx, a.x) || !optional_match(a.dw, a.w))
    return Support::No("invalid causal depthwise SiLU gradients");
  return tensor_layout({&a.dy, &a.x, &a.w}, {&a.dx, ptr(a.dw)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support bias_activation(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.x, 2) || !channel(a.x, a.bias) || !same(a.y, a.x) ||
      !optional_match(a.pre, a.x) || v.act < 0 || v.act > 2)
    return Support::No("bias activation requires BF16 matrices and an exact, tanh or quick GELU mode");
  return tensor_layout({&a.x, &a.bias}, {&a.y, ptr(a.pre)}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support bias_activation_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!data(a.pre, 2) || !same(a.dy, a.pre) || !same(a.dx, a.pre) ||
      (a.dbias && !channel(a.pre, *a.dbias)) || v.act < 0 || v.act > 2)
    return Support::No("invalid bias activation gradients or mode");
  return tensor_layout({&a.dy, &a.pre}, {&a.dx, ptr(a.dbias)}, storage);
}
} // namespace infini::ops::rules
