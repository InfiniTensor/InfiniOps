#include "kernel.h"
#ifdef INFINIOPS_ATEN_ASCENDC
#include <torch_npu/csrc/core/npu/NPUStream.h>
extern "C" void launch_npu_mask_grad(void *, unsigned char *, unsigned char *,
    unsigned char *, unsigned, unsigned, float);
extern "C" void launch_npu_mask_scale(void *, unsigned char *, unsigned char *,
    unsigned char *, unsigned, unsigned, float);
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/attention.h"
#endif
#ifdef INFINIOPS_ATEN_DTK
#include "dtk/attention.h"
#endif
#include "mlu_flash.h"
#include "npu_flash.h"
#include <infini/ops/contracts/flash_attn_segments.h>
#include <infini/ops/contracts/flash_attn_segments_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/scaled_masked_softmax.h>
#include <infini/ops/contracts/scaled_masked_softmax_backward.h>
#include <torch/version.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace infini::ops::aten_ops {
namespace {
using Matrix = at::Tensor;
using I = int64_t;

struct Visibility {
  I left, right;
  Matrix image, cuq, cuk;

  // The mask depends only on token coordinates. Neither forming a mask nor
  // handling ragged offsets requires copying a length from the device.
  Matrix hidden(I start, I end, I qlen, I klen, const Matrix &ref) const {
    if (left == -1 && right == -1 && !cuq.defined()) return {};
    auto opts = ref.options().dtype(qlen + klen > std::numeric_limits<int32_t>::max()
                                        ? at::kLong : at::kInt);
    auto iq = at::arange(start, end, opts);
    auto ik = at::arange(klen, opts);
    Matrix allowed;
    if (cuq.defined()) {
      auto segments = [](const Matrix &pos, const Matrix &cu) {
        return (pos.unsqueeze(1) >= cu.slice(0, 1)).sum(1, false, at::kLong);
      };
      auto sq = segments(iq, cuq), sk = segments(ik, cuk);
      // Align unequal sequences at their bottom-right corners.
      auto aligned = iq - cuq.slice(0, 1).index_select(0, sq) + cuk.slice(0, 1).index_select(0, sq);
      allowed = sq.unsqueeze(1) == sk;
      if (left >= 0) allowed.logical_and_(aligned.unsqueeze(1) - ik <= left);
      if (right >= 0) allowed.logical_and_(ik - aligned.unsqueeze(1) <= right);
    } else {
      auto delta = (iq + (klen - qlen)).unsqueeze(1) - ik;
      if (right >= 0) allowed = delta >= -right;
      if (left >= 0) {
        if (allowed.defined()) allowed.logical_and_(delta <= left);
        else allowed = delta <= left;
      }
    }
    if (image.defined()) {
      auto seg = image.slice(0, start, end).unsqueeze(1);
      allowed.logical_or_((seg >= 0).logical_and(seg == image));
    }
    return allowed.logical_not_();
  }
};

struct Attention {
  I batches, qlen, klen, heads, groups, width;
  double scale;
  Visibility mask;
  Matrix q, k, v, out, lse;

  template<class A>
  Attention(const A &a, Matrix saved, I batch, double alpha, Visibility visibility)
      : batches(batch), qlen(a.q.size(0) / batch), klen(a.k.size(0) / batch),
        heads(a.k.size(1)), groups(a.q.size(1) / heads), width(a.q.size(2)),
        scale(alpha), mask(std::move(visibility)), q(split(view(a.q)).to(at::kFloat)),
        k(split(view(a.k)).reshape({-1, klen, width}).to(at::kFloat)),
        v(split(view(a.v)).reshape({-1, klen, width}).to(at::kFloat)), out(split(view(a.out))) {
    if (saved.defined()) lse = saved.reshape({heads * groups, batches, qlen}).transpose(0, 1);
  }

  // Logical (batch, query heads, length, width). Fold GQA groups into M
  // for GEMM, so a single K/V matrix serves all of its query heads.
  Matrix split(const Matrix &x) const {
    return x.reshape({batches, x.size(0) / batches, x.size(1), width}).transpose(1, 2);
  }

  void compute(Matrix grad = {}, Matrix dq = {}, Matrix dk = {}, Matrix dv = {}) const {
    const bool reverse = grad.defined();
    const auto b = batches * heads;
    auto tile = std::max<I>(1, (16LL << 20) / (b * groups * klen));
    bool normalized = false;
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    const bool short_rows =
#ifdef INFINIOPS_ATEN_BANG
        mask.image.defined() && mask.right == 0 && klen <= 384 &&
#endif
        batches == 1 && qlen == klen && klen <= 1024 &&
                            tile >= qlen && lse.defined() && lse.is_contiguous() &&
                            !mask.cuq.defined() && (!mask.image.defined() || mask.image.is_contiguous());
    normalized = short_rows;
#endif
#ifdef INFINIOPS_ATEN_DTK
    const bool long_rows = batches == 1 && groups == 1 && qlen == 4096 && klen == 4096 &&
                           heads <= 32 && lse.defined() && !mask.cuq.defined() &&
                           mask.left == -1 && mask.right == -1;
    if (long_rows) tile = 512;
    normalized = normalized || long_rows;
#endif
    Matrix dkeys, dvalues;
    if (reverse) {
      grad = split(grad).to(at::kFloat);
      dq = split(dq);
    }
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (I begin = 0; begin < qlen; begin += tile) {
      const I end = std::min(qlen, begin + tile), n = end - begin;
      auto rows = [&](const Matrix &x) { return x.slice(2, begin, end).reshape({b, groups*n, width}); };
      auto block = rows(q);
      auto z = at::bmm(block, k.transpose(1, 2));
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
      if (short_rows)
        gpu::normalize(z.data_ptr<float>(), lse.data_ptr<float>(),
                       mask.image.defined() ? mask.image.data_ptr<int>() : nullptr,
                       b * groups * n, klen, mask.left, mask.right, scale, reverse);
#endif
#ifdef INFINIOPS_ATEN_DTK
      if (long_rows) {
        auto saved = lse.slice(2, begin, end);
        dtk::normalize(z.data_ptr<float>(), saved.data_ptr<float>(), saved.stride(1),
                       saved.stride(2), heads, n, scale, reverse);
      }
#endif
      Matrix hidden;
      if (!normalized) {
        z.mul_(scale);
        hidden = mask.hidden(begin, end, qlen, klen, q);
        if (hidden.defined()) z.view({b, groups, n, klen}).masked_fill_(hidden, -inf);
      }
      if (!reverse) {
        if (!normalized && lse.defined()) {
          auto mx = at::amax(z, {-1}, true);
          // A fully masked query returns O=0 and LSE=+inf in the packed API.
          Matrix empty;
          if (mask.cuq.defined() || (qlen > klen && mask.right >= 0)) {
            empty = mx == -inf;
            mx.masked_fill_(empty, 0);
          }
          z.sub_(mx).exp_();
          auto sum = z.sum(-1, true);
          if (empty.defined()) sum.masked_fill_(empty, 1);
          z.div_(sum);
          auto saved = mx.add_(sum.log_());
          if (empty.defined()) saved.masked_fill_(empty, inf);
          lse.slice(2, begin, end).copy_(saved.view({batches, heads * groups, n}));
        } else if (!normalized) {
          z = at::softmax(z, -1);
          if (hidden.defined()) z.view({b, groups, n, klen}).masked_fill_(hidden, 0);
        }
        out.slice(2, begin, end).copy_(at::bmm(z, v).view({batches, heads * groups, n, width}));
      } else {
        if (!normalized) {
          z.sub_(lse.slice(2, begin, end).reshape({b, groups*n, 1})).exp_();
        }
        auto dy = rows(grad);
        if (begin == 0) dvalues = at::bmm(z.transpose(1, 2), dy);
        else dvalues.baddbmm_(z.transpose(1, 2), dy);
        auto dp = at::bmm(dy, v.transpose(1, 2));
        // Contract uses the FP32 dot with P, before BF16 rounding of O.
#ifdef INFINIOPS_ATEN_GPU_KERNELS
        if (short_rows)
          gpu::softmax_grad(dp.data_ptr<float>(), z.data_ptr<float>(), b * groups * n, klen, scale);
#endif
#ifdef INFINIOPS_ATEN_DTK
        if (long_rows)
          dtk::gradient(dp.data_ptr<float>(), z.data_ptr<float>(), b * n, scale);
#endif
        // BANG C fuses normalization only. Use the device softmax
        // derivative for its probability tensor.
#ifndef INFINIOPS_ATEN_BANG
        if (!normalized)
#endif
        {
          dp = at::_softmax_backward_data(dp, z, -1, at::kFloat).mul_(scale);
        }
        if (begin == 0) dkeys = at::bmm(dp.transpose(1, 2), block);
        else dkeys.baddbmm_(dp.transpose(1, 2), block);
        dq.slice(2, begin, end).copy_(at::bmm(dp, k).view({batches, heads * groups, n, width}));
      }
    }
    if (reverse) {
      split(dk).copy_(dkeys.reshape({batches, heads, klen, width}));
      split(dv).copy_(dvalues.reshape({batches, heads, klen, width}));
    }
  }
};

template<class A, class V>
Attention packed(const A &a, const V &v, Matrix saved) {
  const I count = a.cu_seqlens_q.size(0) - 1;
  // A valid prefix array reaching count * max_length has equal-length
  // segments. Equal-sized windows then take one batched GEMM.
  const I nq = a.q.size(0), nk = a.k.size(0);
  const bool uniform = count == 1 || (nq % count == 0 && nk % count == 0 &&
                                      nq / count == v.max_seqlen_q && nk / count == v.max_seqlen_k);
  auto window = [&](I span) { return span >= nq + nk ? -1 : span; };
  Visibility mask{window(v.window_size[0]), v.causal ? 0 : window(v.window_size[1]), {}, {}, {}};
  if (!uniform) {
    mask.cuq = view(a.cu_seqlens_q);
    mask.cuk = view(a.cu_seqlens_k);
  }
  return {a, saved, uniform ? count : 1,
          v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(2)))), mask};
}

#if defined(USE_MACA) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
// Use the paired ATen Flash kernels for dense sequences on supported
// platforms. Grouped gradients require a shared FP32 reduction. MACA
// causal attention also computes dV in FP32 below while retaining Flash
// for the ungrouped dQ and dK projections.
template<class A, class V>
bool dense_flash(const A &a, const V &v, Matrix lse, Matrix dy = {}, Matrix dq = {},
                Matrix dk = {}, Matrix dv = {}) {
  const auto dim = a.q.size(2), len = a.q.size(0);
  const bool cuda = backend() == Device::Type::kNvidia;
  if (!cuda && backend() != Device::Type::kMetax) return false;
  if (a.q.dtype() != DataType::kBFloat16 || a.cu_seqlens_q.size(0) != 2 ||
      a.k.size(0) != len || len < 128 || len > 4096 ||
      !(dim == 64 || dim == 72 || dim == 128 || dim == 256) ||
      (dy.defined() && a.q.size(1) != a.k.size(1)) ||
      v.window_size[0] != -1 || v.window_size[1] != -1) return false;
  const auto scale = v.softmax_scale.value_or(1. / std::sqrt(double(dim)));
  if (scale <= 0) return false;
  auto dense = [](const Matrix &x) {
    // Interleaved Q/gate and packed QKV views already have unit depth
    // stride, so their padding can be consumed directly.
    return (x.stride(2) == 1 ? x : x.contiguous()).transpose(0, 1).unsqueeze(0);
  };
  auto write = [](Matrix dst, const Matrix &src) {
    dst.copy_(src.squeeze(0).transpose(0, 1));
  };
  auto q = dense(view(a.q)), k = dense(view(a.k)), value = dense(view(a.v));
  if (!dy.defined()) {
    auto result = at::_scaled_dot_product_flash_attention(q, k, value, 0., v.causal, false, scale);
    write(view(a.out), std::get<0>(result));
    if (lse.defined()) lse.copy_(std::get<1>(result).squeeze(0));
  } else {
    // No dropout or packed offsets in this branch. The two RNG arguments
    // and the two cumulative sequence arrays are deliberately undefined.
    auto result = at::_scaled_dot_product_flash_attention_backward(
        dense(dy), q, k, value, dense(view(a.out)), lse.contiguous().unsqueeze(0),
        {}, {}, len, len, 0., v.causal, {}, {}, scale);
    write(dq, std::get<0>(result));
    write(dk, std::get<1>(result));
#if defined(USE_MACA)
    if (v.causal) {
      // MACA 3.5 rounds P inside dV, which can exceed the causal error
      // bound. Keep the fused Q and K derivatives, but compute every dV
      // column as P^T*dO with FP32 probabilities and accumulation. Tile by
      // KV row so each column is written once without a running reduction.
      const I step = std::max<I>(1, (16LL << 20) / (q.size(1) * q.size(2)));
      auto query = q.squeeze(0).to(at::kFloat);
      auto grad = dy.transpose(0, 1).to(at::kFloat);
      auto normalizer = lse.unsqueeze(2);
      for (I j = 0; j < query.size(1); j += step) {
        const I n = std::min(step, query.size(1) - j);
        auto keys = k.squeeze(0).narrow(1, j, n).to(at::kFloat);
        auto prob = at::bmm(query, keys.transpose(1, 2));
#ifdef INFINIOPS_ATEN_GPU_KERNELS
        if (j == 0 && n == query.size(1) && n <= 1024 && lse.is_contiguous()) {
          gpu::normalize(prob.template data_ptr<float>(), lse.data_ptr<float>(), nullptr,
                         query.size(0) * n, n, -1, 0, scale, true);
        } else
#endif
        {
          prob.mul_(scale).sub_(normalizer).exp_().tril_(-j);
        }
        auto block = at::bmm(prob.transpose(1, 2), grad);
        dv.narrow(0, j, n).copy_(block.transpose(0, 1));
      }
      return true;
    }
#endif
    write(dv, std::get<2>(result));
  }
  return true;
}
#endif

struct PackedForward : Kernel<contracts::FlashAttnVarlenFunc> {
  static Support accepts(const Args &a, const Attrs &) {
    if (a.alibi_slopes || a.block_table) return Support::No("ATen attention requires packed QKV without ALiBi");
    return Support::Yes();
  }
  static void run(const Args &a, const Attrs &v) {
    auto saved = a.softmax_lse ? view(*a.softmax_lse) : Matrix();
#if defined(USE_MACA) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
    if (backend() == Device::Type::kAscend && npu_flash(a, v, saved)) return;
    if (backend() == Device::Type::kCambricon && mlu_flash(a, v, saved)) return;
    if (dense_flash(a, v, saved)) return;
#endif
    packed(a, v, saved).compute();
  }
};

struct PackedBackward : Kernel<contracts::FlashAttnVarlenBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto saved = view(a.softmax_lse), grad = view(a.grad_out);
    auto dq = view(a.dq), dk = view(a.dk), dv = view(a.dv);
#if defined(USE_MACA) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
    if (backend() == Device::Type::kAscend && npu_flash(a, v, saved, grad, dq, dk, dv)) return;
    if (backend() == Device::Type::kCambricon && mlu_flash(a, v, saved, grad, dq, dk, dv)) return;
    if (dense_flash(a, v, saved, grad, dq, dk, dv)) return;
#endif
    packed(a, v, saved).compute(grad, dq, dk, dv);
  }
};

template<class A, class V>
Attention segmented(const A &a, const V &v) {
  I left = v.window_tokens < 0 || v.window_tokens >= I(a.q.size(0)) ? -1 : v.window_tokens - 1;
  return {a, view(a.softmax_lse), 1, v.scale, Visibility{left, 0, view(a.segment), {}, {}}};
}

struct SegmentsForward : Kernel<contracts::FlashAttnSegments> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) { segmented(a, v).compute(); }
};

struct SegmentsBackward : Kernel<contracts::FlashAttnSegmentsBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    segmented(a, v).compute(view(a.grad_out), view(a.dq), view(a.dk), view(a.dv));
  }
};

struct ScaledMaskedForward : Kernel<contracts::ScaledMaskedSoftmax> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    const auto n = a.score.size(-1);
    if (a.mask.size(0) == 1 && a.mask.size(1) == 1 && a.score.size(2) == n &&
        n <= 1024 && a.score.numel() <= INT32_MAX && a.score.IsContiguous() &&
        a.mask.IsContiguous() && a.prob.IsContiguous() && a.p32.IsContiguous()) {
      gpu::masked(a.score.data(), a.mask.data(), const_cast<void *>(a.prob.data()),
                  const_cast<void *>(a.p32.data()), a.score.numel() / n, n, v.scale, false);
      return;
    }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    if (a.score.size(0) == 1 && a.mask.size(1) == 1 && a.score.size(2) == a.score.size(3) &&
        a.score.IsContiguous() && a.mask.IsContiguous() && a.p32.IsContiguous() &&
        a.score.numel() <= INT32_MAX && a.mask.numel() >= 4096) {
      auto prob = view(a.prob), saved = view(a.p32);
      auto ptr = [](const Tensor &x) {
        return static_cast<unsigned char *>(const_cast<void *>(x.data()));
      };
      launch_npu_mask_scale(c10_npu::getCurrentNPUStream().stream(), ptr(a.score),
                            ptr(a.mask), ptr(a.p32), a.score.size(1), a.mask.numel(), v.scale);
      at::softmax_out(saved, saved, -1, at::kFloat);
      prob.copy_(saved);
      return;
    }
#endif
#ifdef INFINIOPS_ATEN_BANG
    // With a power-of-two scale CNNL can shift the BF16 exponent and
    // add the mask in one operation. Keep explicit rounding otherwise.
    int exponent = 0;
    if (a.prob.IsContiguous() && a.p32.IsContiguous() &&
        std::frexp(v.scale, &exponent) == 0.5f && v.scale <= 1.f && v.scale >= 0.015625f) {
      auto prob = view(a.prob), saved = view(a.p32);
      at::add_out(prob, view(a.mask), view(a.score), v.scale);
      at::softmax_out(saved, prob, -1, at::kFloat);
      prob.copy_(saved);
      return;
    }
#endif
    auto scores = view(a.score).mul(v.scale).add_(view(a.mask));
    auto saved = view(a.p32);
    at::softmax_out(saved, scores, -1, at::kFloat);
    view(a.prob).copy_(saved);
  }
};

struct ScaledMaskedBackward : Kernel<contracts::ScaledMaskedSoftmaxBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  // The VJP is rounded to BF16, but the contract keeps scale in FP32.
  // In-place BF16 multiplication can narrow its scalar operand as well.
  static void scale_vjp(at::Tensor dx, float scale) {
    if (scale == 1.f) return;
    if (static_cast<float>(at::BFloat16(scale)) == scale)
      dx.mul_(scale);
    else
      dx.copy_(dx.to(at::kFloat).mul_(scale));
  }

  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    const auto n = a.p32.size(-1);
    if (n <= 1024 && a.p32.numel() <= INT32_MAX && a.dprob.IsContiguous() &&
        a.p32.IsContiguous() && a.dscore.IsContiguous()) {
      gpu::masked(a.dprob.data(), nullptr, const_cast<void *>(a.dscore.data()),
                  const_cast<void *>(a.p32.data()), a.p32.numel() / n, n, v.scale, true);
      return;
    }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
    const auto width = a.p32.size(-1), rows = a.p32.numel() / width;
    if (width >= 64 && width <= 704 && rows % 8 == 0 && a.p32.numel() <= INT32_MAX &&
        a.dprob.IsContiguous() && a.p32.IsContiguous() && a.dscore.IsContiguous()) {
      auto ptr = [](const Tensor &x) {
        return static_cast<unsigned char *>(const_cast<void *>(x.data()));
      };
      launch_npu_mask_grad(c10_npu::getCurrentNPUStream().stream(), ptr(a.dprob),
                           ptr(a.p32), ptr(a.dscore), rows, width, v.scale);
      return;
    }
#endif
#if defined(INFINIOPS_ATEN_BANG) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 12
    // CNNL accepts BF16 incoming gradients and FP32 probabilities.
    // Write the rounded VJP directly; apply the scale after that cast.
    if (a.dprob.IsContiguous() && a.p32.IsContiguous() && a.dscore.IsContiguous()) {
      auto dx = view(a.dscore);
      at::_softmax_backward_data_out(dx, view(a.dprob), view(a.p32), -1, at::kBFloat16);
      scale_vjp(dx, v.scale);
      return;
    }
#endif
    auto p = view(a.p32);
    auto dx = at::_softmax_backward_data(view(a.dprob).to(at::kFloat), p, -1, at::kFloat);
    scale_vjp(view(a.dscore).copy_(dx), v.scale);
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenAttentionGroup {
  static void publish(infini::ops::sdk::Registry &r);
};
void AtenAttentionGroup::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
#ifdef INFINIOPS_ATEN_EXTENSION_UNIT
  // Supplies the public base when a backend only publishes domain variants.
  bind<PackedBackward>(r);
#else
  bind<PackedForward>(r);
  bind<PackedBackward>(r);
  bind<SegmentsForward>(r);
  bind<SegmentsBackward>(r);
  bind<ScaledMaskedForward>(r);
  bind<ScaledMaskedBackward>(r);
#endif
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenAttentionGroup)
