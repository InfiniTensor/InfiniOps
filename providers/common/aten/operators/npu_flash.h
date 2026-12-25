#pragma once
#include "kernel.h"
#include <ATen/core/dispatch/Dispatcher.h>
#include <cmath>

namespace infini::ops::aten_ops {

// Dense packed sequences can use the BSND interface without copying prefix
// lengths to the host. Other layouts continue through the tiled implementation.
template<class Args, class Attrs>
bool npu_flash(const Args &a, const Attrs &v, const at::Tensor &lse, at::Tensor dy = {},
               at::Tensor dq = {}, at::Tensor dk = {}, at::Tensor dv = {}) {
  const int64_t len = a.q.size(0), heads = a.q.size(1), width = a.q.size(2);
  if (backend() != Device::Type::kAscend || a.q.dtype() != DataType::kBFloat16 ||
      a.cu_seqlens_q.size(0) != 2 || a.k.size(0) != len ||
      len < 128 || len > 4096 || (width != 64 && width != 72 && width != 128 && width != 256) ||
      v.window_size[0] != -1 || v.window_size[1] != -1) return false;
  // GQA dV must reduce before rounding. The vendor grouped backward
  // can round each head first, so use the FP32 path for that case.
  if (dy.defined() && a.k.size(1) != heads) return false;
  const double scale = v.softmax_scale.value_or(1. / std::sqrt(double(width)));
  if (scale <= 0) return false;
  static const auto forward = c10::Dispatcher::singleton().findSchema({"npu::npu_fusion_attention", ""});
  static const auto backward = c10::Dispatcher::singleton().findSchema({"npu::npu_fusion_attention_grad", ""});
  if (!forward || !backward) return false;
  const bool reverse = dy.defined();
  const auto &op = reverse ? *backward : *forward;
  auto dense = [](const at::Tensor &x) { return x.contiguous().unsqueeze(0); };
  std::vector<c10::IValue> args{dense(view(a.q)), dense(view(a.k)), dense(view(a.v))};
  if (reverse) args.emplace_back(dense(dy));
  args.emplace_back(heads);
  args.emplace_back("BSND");

  // Ascend broadcasts each row statistic across eight FP32 lanes. The
  // backward consumes exp(score - max) / sum. Setting max=LSE and sum=1
  // preserves this probability without retaining vendor-specific state.
  at::Tensor maximum;
  if (reverse)
    maximum = lse.unsqueeze(0).unsqueeze(-1).expand({1, heads, len, 8}).contiguous();
  const auto &fields = op.schema().arguments();
  args.reserve(fields.size());
  for (size_t i = args.size(); i < fields.size(); ++i) {
    const auto &f = fields[i];
    const auto &name = f.name();
    if (name == "scale" || name == "scale_value") args.emplace_back(scale);
    // No dropout. Avoid a secondary mask-generation stream in graph capture.
    else if (name == "gen_mask_parallel") args.emplace_back(false);
    else if (v.causal && name == "atten_mask")
      args.emplace_back(at::ones({len, len}, args[0].toTensor().options().dtype(at::kBool)).triu(1));
    else if (reverse && name == "attention_in") args.emplace_back(dense(view(a.out)));
    else if (reverse && name == "softmax_max") args.emplace_back(maximum);
    else if (reverse && name == "softmax_sum") args.emplace_back(at::ones_like(maximum));
    else if (f.default_value()) args.push_back(*f.default_value());
    else return false;
  }
  op.callBoxed(&args);
  auto write = [&](at::Tensor dst, size_t index) { dst.copy_(args[index].toTensor().squeeze(0)); };
  if (reverse) {
    write(dq, 0);
    write(dk, 1);
    write(dv, 2);
  } else {
    write(view(a.out), 0);
    if (lse.defined()) {
      auto row = [&](size_t index) { return args[index].toTensor().select(0, 0).select(-1, 0); };
      lse.copy_(row(2).log().add_(row(1)));
    }
  }
  return true;
}
} // namespace infini::ops::aten_ops
