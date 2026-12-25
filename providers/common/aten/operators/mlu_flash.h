#pragma once
#include "kernel.h"
#include <torch/version.h>
#include <cmath>

namespace infini::ops::aten_ops {

// torch_mlu exposes fused attention through the PrivateUse1 SDPA override.
// The dense entry point consumes BHSD views and returns FP32 [B,H,S] LSE.
template<class Args, class Attrs>
bool mlu_flash(const Args &a, const Attrs &v, const at::Tensor &lse, at::Tensor dy = {},
               at::Tensor dq = {}, at::Tensor dk = {}, at::Tensor dv = {}) {
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 12
  const auto len = a.q.size(0), dim = a.q.size(2);
  if (backend() != Device::Type::kCambricon || a.q.dtype() != DataType::kBFloat16 ||
      a.cu_seqlens_q.size(0) != 2 || a.k.size(0) != len || a.k.size(1) != a.q.size(1) ||
      len < 128 || len > 4096 || !(dim == 64 || dim == 72 || dim == 128) ||
      (dy.defined() && v.causal) || // BF16 causal dV exceeds the gradient tolerance.
      v.window_size[0] != -1 || v.window_size[1] != -1) return false;
  const auto scale = v.softmax_scale.value_or(1. / std::sqrt(double(dim)));
  if (!(scale > 0)) return false;
  auto dense = [](const at::Tensor &t) {
    return (t.stride(2) == 1 ? t : t.contiguous()).transpose(0, 1).unsqueeze(0);
  };
  auto write = [](at::Tensor dst, const at::Tensor &src) {
    dst.copy_(src.squeeze(0).transpose(0, 1));
  };
  auto q = dense(view(a.q)), k = dense(view(a.k)), value = dense(view(a.v));
  if (!dy.defined()) {
    auto result = at::_scaled_dot_product_fused_attention_overrideable(
        q, k, value, {}, 0., v.causal, false, scale);
    write(view(a.out), std::get<0>(result));
    if (lse.defined()) lse.copy_(std::get<1>(result).squeeze(0));
  } else {
    // No user bias, packed offsets or dropout state in this specialization.
    auto result = at::_scaled_dot_product_fused_attention_overrideable_backward(
        dense(dy), q, k, value, {}, {true, true, true, false}, dense(view(a.out)),
        lse.contiguous().unsqueeze(0), {}, {}, len, len, 0., v.causal, {}, {}, scale);
    write(dq, std::get<0>(result));
    write(dk, std::get<1>(result));
    write(dv, std::get<2>(result));
  }
  return true;
#else
  return false;
#endif
}
} // namespace infini::ops::aten_ops
