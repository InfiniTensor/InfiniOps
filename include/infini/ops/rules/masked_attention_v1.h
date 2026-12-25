#pragma once
#include <infini/ops/rules/tensor_layout.h>
#include <cmath>
#include <limits>

namespace infini::ops::rules {
namespace masked_attention {
template<class Shape> inline bool bf16(const Tensor &x, const Shape &shape) {
  return x.dtype() == DataType::kBFloat16 && x.shape() == shape;
}

template <class Args, class Attrs>
bool segmented(const Args &a, const Attrs &v) {
  if (a.q.ndim() != 3 || a.k.ndim() != 3 || a.q.dtype() != DataType::kBFloat16 ||
      a.k.dtype() != DataType::kBFloat16 || !bf16(a.v, a.k.shape()) ||
      !bf16(a.out, a.q.shape())) return false;
  const auto t = a.q.size(0), h = a.q.size(1), j = a.k.size(1);
  const auto prefix = [](const Tensor &x) {
    return x.dtype() == DataType::kInt32 && x.shape() == Tensor::Shape{2};
  };
  return t && t <= std::numeric_limits<int32_t>::max() && h && j && h % j == 0 &&
         a.k.size(0) == t && a.q.size(2) && a.q.size(2) == a.k.size(2) &&
         prefix(a.cu_seqlens_q) && prefix(a.cu_seqlens_k) &&
         a.segment.dtype() == DataType::kInt32 && a.segment.shape() == Tensor::Shape{t} &&
         a.softmax_lse.dtype() == DataType::kFloat32 &&
         a.softmax_lse.shape() == Tensor::Shape{h, t} && std::isfinite(v.scale) &&
         (v.window_tokens == -1 || v.window_tokens > 0);
}

inline bool probabilities(const Tensor &x, const Tensor &p) {
  return x.ndim() == 4 && x.size(0) && x.size(1) && x.size(2) &&
         x.size(3) && bf16(x, p.shape()) && p.dtype() == DataType::kFloat32;
}
} // namespace masked_attention

template <unsigned Version, class Args, class Attrs>
Support flash_attn_segments(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!masked_attention::segmented(a, v))
    return Support::No("expected single-sequence grouped BF16 attention, i32 segments and FP32 LSE");
  return tensor_layout({&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k, &a.segment},
                         {&a.out, &a.softmax_lse}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support flash_attn_segments_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace masked_attention;
  if (!segmented(a, v) || !bf16(a.grad_out, a.out.shape()) || !bf16(a.dq, a.q.shape()) ||
      !bf16(a.dk, a.k.shape()) || !bf16(a.dv, a.v.shape()))
    return Support::No("segmented attention gradient metadata differs from forward");
  return tensor_layout({&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k, &a.segment,
                          &a.out, &a.softmax_lse, &a.grad_out}, {&a.dq, &a.dk, &a.dv}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support scaled_masked_softmax(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!std::isfinite(v.scale) || !masked_attention::probabilities(a.score, a.p32) ||
      !masked_attention::bf16(a.prob, a.score.shape()) ||
      a.mask.ndim() != 4 || a.mask.dtype() != DataType::kBFloat16 ||
      (a.mask.size(0) != 1 && a.mask.size(0) != a.score.size(0)) ||
      (a.mask.size(1) != 1 && a.mask.size(1) != a.score.size(1)) ||
      a.mask.size(2) != a.score.size(2) || a.mask.size(3) != a.score.size(3))
    return Support::No("expected [N,H,Q,K] BF16 scores, broadcastable additive mask and FP32 saved probabilities");
  return tensor_layout({&a.score, &a.mask}, {&a.prob, &a.p32}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support scaled_masked_softmax_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!std::isfinite(v.scale) || !masked_attention::probabilities(a.dprob, a.p32) ||
      !masked_attention::bf16(a.dscore, a.dprob.shape()))
    return Support::No("softmax gradients must be BF16 tensors matching FP32 saved probabilities");
  return tensor_layout({&a.dprob, &a.p32}, {&a.dscore}, storage);
}
} // namespace infini::ops::rules
